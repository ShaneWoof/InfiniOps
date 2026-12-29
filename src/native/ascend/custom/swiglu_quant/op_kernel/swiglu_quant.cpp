#include "kernel_operator.h"

template <typename T>
class KernelSwiGluQuant {
 public:
  __aicore__ inline void Init(GM_ADDR gate_up, GM_ADDR packed, GM_ADDR scale,
                              GM_ADDR counts, int64_t rows, int64_t cols,
                              int64_t count_groups) {
    rows_ = rows;
    cols_ = cols;
    count_groups_ = count_groups;
    if (count_groups_ > 0) {
      counts_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(counts),
                                 count_groups);
      pipe_.InitBuffer(
          counts_buffer_,
          static_cast<uint32_t>(
              ((count_groups * sizeof(int64_t) + 31) / 32) * 32));
    }

    gate_up_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gate_up),
                                rows * cols * 2);
    packed_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed),
                               rows * cols);
    scale_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), rows);

    const int32_t col_count = static_cast<int32_t>(cols);
    pipe_.InitBuffer(input_queue_, 1,
                     static_cast<uint32_t>(2 * col_count * sizeof(T)));
    pipe_.InitBuffer(output_queue_, 1,
                     static_cast<uint32_t>(col_count * sizeof(int8_t)));
    const int64_t scale_elems = rows_per_block_ < 8 ? 8 : rows_per_block_;
    pipe_.InitBuffer(scale_queue_, 1,
                     static_cast<uint32_t>(scale_elems * sizeof(float)));
    pipe_.InitBuffer(fp32_buffer_, static_cast<uint32_t>(2 * col_count * sizeof(float)));
    pipe_.InitBuffer(neg_buffer_, static_cast<uint32_t>(col_count * sizeof(float)));
    pipe_.InitBuffer(abs_buffer_, static_cast<uint32_t>(col_count * sizeof(float)));
    pipe_.InitBuffer(fp16_buffer_, static_cast<uint32_t>(col_count * sizeof(half)));

    constexpr int32_t elems_per_repeat = 256 / sizeof(float);
    constexpr int32_t elems_per_block = 32 / sizeof(float);
    const int32_t first_repeat =
        (col_count + elems_per_repeat - 1) / elems_per_repeat;
    const int32_t reduce_tmp_elems =
        ((first_repeat + elems_per_block - 1) / elems_per_block) *
        elems_per_block;
    pipe_.InitBuffer(reduce_tmp_buffer_,
                     static_cast<uint32_t>(reduce_tmp_elems * sizeof(float)));
    pipe_.InitBuffer(max_buffer_, 32);
  }

  __aicore__ inline void Process() {
    if (count_groups_ <= 0) {
      effective_rows_ = rows_;
    } else {
      auto counts_local = counts_buffer_.Get<int64_t>();
      AscendC::DataCopyExtParams count_params{
          1, static_cast<uint32_t>(count_groups_ * sizeof(int64_t)), 0, 0, 0};
      AscendC::DataCopyPadExtParams<int64_t> count_pad{false, 0, 0, 0};
      AscendC::DataCopyPad(counts_local, counts_gm_, count_params, count_pad);
      AscendC::PipeBarrier<PIPE_ALL>();
      int64_t total_rows = 0;
      for (int64_t i = 0; i < count_groups_; ++i) {
        total_rows += counts_local.GetValue(i);
      }
      effective_rows_ = total_rows < rows_ ? total_rows : rows_;
    }
    if (effective_rows_ <= 0) return;
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_count = AscendC::GetBlockNum();
    rows_per_block_ = (effective_rows_ + block_count - 1) / block_count;
    row_begin_ = block_idx * rows_per_block_;
    row_end_ = row_begin_ + rows_per_block_;
    if (row_end_ > effective_rows_) row_end_ = effective_rows_;
    if (row_begin_ >= row_end_) return;
    auto scale_output = scale_queue_.AllocTensor<float>();
    for (int64_t row = row_begin_; row < row_end_; ++row) {
      CopyIn(row);
      Compute(row, scale_output);
      CopyOut(row);
    }
    scale_queue_.EnQue(scale_output);
    CopyScaleOut();
  }

 private:
  __aicore__ inline void CopyIn(int64_t row) {
    auto input = input_queue_.AllocTensor<T>();
    AscendC::DataCopyExtParams params{
        1, static_cast<uint32_t>(2 * cols_ * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
    AscendC::DataCopyPad(input, gate_up_gm_[row * cols_ * 2], params, pad);
    input_queue_.EnQue(input);
  }

  __aicore__ inline void Compute(
      int64_t row, AscendC::LocalTensor<float>& scale_output) {
    auto input = input_queue_.DeQue<T>();
    auto output = output_queue_.AllocTensor<int8_t>();
    auto fp = fp32_buffer_.Get<float>();
    auto fp_gate = fp;
    auto fp_up = fp[cols_];
    auto neg = neg_buffer_.Get<float>();
    auto abs_value = abs_buffer_.Get<float>();
    auto fp16 = fp16_buffer_.Get<half>();
    auto reduce_tmp = reduce_tmp_buffer_.Get<float>();
    auto max_value = max_buffer_.Get<float>();
    const int32_t count = static_cast<int32_t>(cols_);

    AscendC::Cast(fp, input, AscendC::RoundMode::CAST_NONE, 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(neg, fp_gate, -1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(neg, neg, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(neg, neg, 1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(fp_gate, fp_gate, neg, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(fp_gate, fp_gate, fp_up, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Abs(abs_value, fp_gate, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax(max_value, abs_value, reduce_tmp, count);

    const float abs_max = max_value.GetValue(0);
    const float scale = abs_max > 0.0f ? abs_max / 127.0f : 1.0f;
    const float multiplier = abs_max > 0.0f ? 127.0f / abs_max : 0.0f;
    AscendC::Muls(fp_gate, fp_gate, multiplier, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(fp16, fp_gate, AscendC::RoundMode::CAST_ROUND, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(output, fp16, AscendC::RoundMode::CAST_RINT, count);
    scale_output.SetValue(row - row_begin_, scale);

    input_queue_.FreeTensor(input);
    output_queue_.EnQue(output);
  }

  __aicore__ inline void CopyOut(int64_t row) {
    auto output = output_queue_.DeQue<int8_t>();
    AscendC::DataCopyExtParams params{
        1, static_cast<uint32_t>(cols_ * sizeof(int8_t)), 0, 0, 0};
    AscendC::DataCopyPad(packed_gm_[row * cols_], output, params);
    output_queue_.FreeTensor(output);
  }

  __aicore__ inline void CopyScaleOut() {
    auto scale_output = scale_queue_.DeQue<float>();
    AscendC::DataCopyExtParams params{
        1, static_cast<uint32_t>((row_end_ - row_begin_) * sizeof(float)),
        0, 0, 0};
    AscendC::DataCopyPad(scale_gm_[row_begin_], scale_output, params);
    scale_queue_.FreeTensor(scale_output);
  }

  AscendC::TPipe pipe_;
  AscendC::TQue<AscendC::TPosition::VECIN, 1> input_queue_;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_queue_;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> scale_queue_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fp32_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> neg_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> abs_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fp16_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> reduce_tmp_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> max_buffer_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> counts_buffer_;
  AscendC::GlobalTensor<T> gate_up_gm_;
  AscendC::GlobalTensor<int8_t> packed_gm_;
  AscendC::GlobalTensor<float> scale_gm_;
  AscendC::GlobalTensor<int64_t> counts_gm_;
  int64_t rows_{0};
  int64_t effective_rows_{0};
  int64_t count_groups_{0};
  int64_t cols_{0};
  int64_t rows_per_block_{0};
  int64_t row_begin_{0};
  int64_t row_end_{0};
};

extern "C" __global__ __aicore__ void swiglu_quant(
    GM_ADDR gate_up, GM_ADDR packed, GM_ADDR scale, GM_ADDR counts,
    int64_t rows, int64_t cols, int64_t count_groups, int64_t dtype_code) {
  if (dtype_code == 0) {
    KernelSwiGluQuant<half> op;
    op.Init(gate_up, packed, scale, counts, rows, cols, count_groups);
    op.Process();
  } else {
    KernelSwiGluQuant<bfloat16_t> op;
    op.Init(gate_up, packed, scale, counts, rows, cols, count_groups);
    op.Process();
  }
}
