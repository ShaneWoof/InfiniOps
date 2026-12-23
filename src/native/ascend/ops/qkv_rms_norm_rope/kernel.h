#ifndef INFINI_OPS_ASCEND_QKV_RMS_NORM_ROPE_KERNEL_H_
#define INFINI_OPS_ASCEND_QKV_RMS_NORM_ROPE_KERNEL_H_

#include <cstring>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_qkv_rms_norm_rope_cache.h"
#include "base/qkv_rms_norm_rope.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<QkvRmsNormRope, Device::Type::kAscend, 0>
    : public QkvRmsNormRope {
 public:
  static bool supports(Tensor q_out, Tensor k_out, Tensor v_out,
                       const Tensor qkv, const Tensor q_gamma,
                       const Tensor k_gamma, const Tensor cos,
                       const Tensor sin, const Tensor index,
                       const Tensor k_cache, const Tensor v_cache,
                       int64_t q_heads, int64_t kv_heads, int64_t head_dim,
                       double epsilon) {
    if (qkv.device().type() != Device::Type::kAscend ||
        (qkv.dtype() != DataType::kFloat16 &&
         qkv.dtype() != DataType::kBFloat16) ||
        qkv.ndim() != 2 || !qkv.IsContiguous() || q_heads <= 0 ||
        kv_heads <= 0 || head_dim <= 0 || head_dim % 16 != 0 ||
        epsilon <= 0.0) {
      return false;
    }
    const auto tokens = qkv.size(0);
    const auto total_width =
        static_cast<size_t>(q_heads + 2 * kv_heads) * head_dim;
    if (tokens == 0 || qkv.size(1) != total_width) return false;
    const auto dev = qkv.device();
    for (const auto& t : {q_gamma, k_gamma}) {
      if (t.device() != dev || t.dtype() != qkv.dtype() || t.ndim() != 1 ||
          t.size(0) != static_cast<size_t>(head_dim) || !t.IsContiguous())
        return false;
    }
    for (const auto& t : {cos, sin}) {
      if (t.device() != dev || t.dtype() != qkv.dtype() || t.ndim() != 2 ||
          t.size(0) != tokens ||
          t.size(1) != static_cast<size_t>(head_dim) || !t.IsContiguous())
        return false;
    }
    if (index.device() != dev || index.dtype() != DataType::kInt64 ||
        index.ndim() != 1 || index.size(0) != tokens || !index.IsContiguous())
      return false;
    if (!cache_shape_ok(k_cache, tokens, kv_heads, head_dim, qkv, v_cache))
      return false;
    if (q_out.device() != dev || q_out.dtype() != qkv.dtype() ||
        q_out.ndim() != 2 || q_out.size(0) != tokens ||
        q_out.size(1) != static_cast<size_t>(q_heads * head_dim) ||
        !q_out.IsContiguous())
      return false;
    for (const auto& t : {k_out, v_out}) {
      if (t.device() != dev || t.dtype() != qkv.dtype() || t.ndim() != 2 ||
          t.size(0) != tokens ||
          t.size(1) != static_cast<size_t>(kv_heads * head_dim) ||
          !t.IsContiguous())
        return false;
    }
    return true;
  }

  Operator(Tensor q_out, Tensor k_out, Tensor v_out, const Tensor qkv,
           const Tensor q_gamma, const Tensor k_gamma, const Tensor cos,
           const Tensor sin, const Tensor index, const Tensor k_cache,
           const Tensor v_cache, int64_t q_heads, int64_t kv_heads,
           int64_t head_dim, double epsilon)
      : QkvRmsNormRope(q_out, k_out, v_out, qkv, q_gamma, k_gamma, cos, sin,
                       index, k_cache, v_cache, q_heads, kv_heads, head_dim,
                       epsilon),
        q_out_cache_(q_out),
        k_out_cache_(k_out),
        v_out_cache_(v_out),
        qkv_cache_(qkv),
        qg_cache_(q_gamma),
        kg_cache_(k_gamma),
        cos_cache_(cos),
        sin_cache_(sin),
        index_cache_(index),
        k_cache_cache_(k_cache),
        v_cache_cache_(v_cache),
        tokens_(static_cast<int64_t>(qkv.size(0))),
        q_heads_(q_heads),
        kv_heads_(kv_heads),
        head_dim_(head_dim),
        epsilon_(epsilon) {
    if (!supports(q_out, k_out, v_out, qkv, q_gamma, k_gamma, cos, sin,
                  index, k_cache, v_cache, q_heads, kv_heads, head_dim,
                  epsilon)) {
      throw std::invalid_argument(
          "unsupported Ascend QkvRmsNormRope operands");
    }
    const int64_t total_heads = q_heads + 2 * kv_heads;
    int64_t qkv_size_vals[4] = {1, tokens_, total_heads, head_dim_};
    qkv_size_ = aclCreateIntArray(qkv_size_vals, 4);
    int64_t head_nums_vals[3] = {q_heads_, kv_heads_, kv_heads_};
    head_nums_ = aclCreateIntArray(head_nums_vals, 3);
    std::memset(cache_mode_, 0, sizeof(cache_mode_));
    std::strncpy(cache_mode_, "PA_NZ", sizeof(cache_mode_) - 1);
    if (!qkv_size_ || !head_nums_) {
      throw std::runtime_error(
          "Ascend QkvRmsNormRope attribute creation failed");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    if (qkv_size_) aclDestroyIntArray(qkv_size_);
    if (head_nums_) aclDestroyIntArray(head_nums_);
    q_out_cache_.release();
    k_out_cache_.release();
    v_out_cache_.release();
    qkv_cache_.release();
    qg_cache_.release();
    kg_cache_.release();
    cos_cache_.release();
    sin_cache_.release();
    index_cache_.release();
    k_cache_cache_.release();
    v_cache_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor q_out, Tensor k_out, Tensor v_out, const Tensor qkv,
                  const Tensor q_gamma, const Tensor k_gamma, const Tensor cos,
                  const Tensor sin, const Tensor index, const Tensor k_cache,
                  const Tensor v_cache, int64_t q_heads, int64_t kv_heads,
                  int64_t head_dim, double epsilon) const override {
    if (!supports(q_out, k_out, v_out, qkv, q_gamma, k_gamma, cos, sin,
                  index, k_cache, v_cache, q_heads, kv_heads, head_dim,
                  epsilon) ||
        q_heads != q_heads_ || kv_heads != kv_heads_ ||
        head_dim != head_dim_ ||
        static_cast<int64_t>(qkv.size(0)) != tokens_) {
      throw std::invalid_argument(
          "Ascend QkvRmsNormRope operands changed after planning");
    }
    auto* t_q_out = q_out_cache_.get(q_out.data());
    auto* t_k_out = k_out_cache_.get(k_out.data());
    auto* t_v_out = v_out_cache_.get(v_out.data());
    auto* t_qkv = qkv_cache_.get(const_cast<void*>(qkv.data()));
    auto* t_qg = qg_cache_.get(const_cast<void*>(q_gamma.data()));
    auto* t_kg = kg_cache_.get(const_cast<void*>(k_gamma.data()));
    auto* t_cos = cos_cache_.get(const_cast<void*>(cos.data()));
    auto* t_sin = sin_cache_.get(const_cast<void*>(sin.data()));
    auto* t_index = index_cache_.get(const_cast<void*>(index.data()));
    auto* t_k_cache = k_cache_cache_.get(const_cast<void*>(k_cache.data()));
    auto* t_v_cache = v_cache_cache_.get(const_cast<void*>(v_cache.data()));

    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    ascend::CheckAcl(
        aclnnQkvRmsNormRopeCacheGetWorkspaceSize(
            t_qkv, t_qg, t_kg, t_cos, t_sin, t_index, t_q_out, t_k_cache,
            t_v_cache, nullptr, nullptr, nullptr, nullptr, qkv_size_,
            head_nums_, epsilon_, const_cast<char*>(cache_mode_), t_q_out, t_k_out, t_v_out,
            &workspace_size, &executor),
        "QkvRmsNormRope workspace query");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size, "qkv_rms_norm_rope");
    ascend::CheckAcl(
        aclnnQkvRmsNormRopeCache(arena.buf, workspace_size, executor, stream),
        "QkvRmsNormRope execution");
  }

 private:
  static bool cache_shape_ok(const Tensor k_cache, int64_t tokens,
                             int64_t kv_heads, int64_t head_dim,
                             const Tensor qkv, const Tensor v_cache) {
    (void)tokens;
    const auto dev = qkv.device();
    const size_t d1 = static_cast<size_t>(kv_heads) *
                      static_cast<size_t>(head_dim / 16);
    if (k_cache.device() != dev || v_cache.device() != dev ||
        k_cache.dtype() != qkv.dtype() || v_cache.dtype() != qkv.dtype() ||
        k_cache.ndim() != 4 || v_cache.ndim() != 4 ||
        k_cache.shape() != v_cache.shape() || !k_cache.IsContiguous() ||
        !v_cache.IsContiguous()) {
      return false;
    }
    const auto& shape = k_cache.shape();
    return shape[0] >= 1 && shape[1] == d1 && shape[2] == 128 &&
           shape[3] == 16;
  }

  mutable ascend::AclTensorCache q_out_cache_;
  mutable ascend::AclTensorCache k_out_cache_;
  mutable ascend::AclTensorCache v_out_cache_;
  mutable ascend::AclTensorCache qkv_cache_;
  mutable ascend::AclTensorCache qg_cache_;
  mutable ascend::AclTensorCache kg_cache_;
  mutable ascend::AclTensorCache cos_cache_;
  mutable ascend::AclTensorCache sin_cache_;
  mutable ascend::AclTensorCache index_cache_;
  mutable ascend::AclTensorCache k_cache_cache_;
  mutable ascend::AclTensorCache v_cache_cache_;
  int64_t tokens_;
  int64_t q_heads_;
  int64_t kv_heads_;
  int64_t head_dim_;
  double epsilon_;
  aclIntArray* qkv_size_{nullptr};
  aclIntArray* head_nums_{nullptr};
  char cache_mode_[16]{};
};

}  // namespace infini::ops

#endif
