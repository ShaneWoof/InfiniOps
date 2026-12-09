#ifndef INFINI_OPS_ASCEND_I8_GEMM_KERNEL_H_
#define INFINI_OPS_ASCEND_I8_GEMM_KERNEL_H_

#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "base/i8_gemm.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// W8A8 int8 GEMM (Ascend): c[m,n] = (a[m,k] * as[m]) @ (b[k,n] * bs[n]) + bias
//   a  : int8   [m, k]  （per-token 动态量化后的激活）
//   as : float  [m, 1]  （per-token 激活量化 scale）
//   b  : int8   [k, n]  （底层按 [n, k] 连续存放时用 transposeX2 表达）
//   bs : float  [n, 1]  （per-channel 权重量化 scale）
//   c  : bf16/fp16/fp32 [m, n]
//
// executor/aclTensor 按 (m, n, k) 缓存：MoE 逐专家调用时 m 会变化，
// 复用不同 shape 的 executor 会用错误的 shape 计算，因此必须按 shape 分开缓存。
template <>
class Operator<I8Gemm, Device::Type::kAscend> : public I8Gemm {
 public:
  Operator(Tensor c, const Tensor a, const Tensor as, const Tensor b,
           const Tensor bs, const std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias), has_bias_(bias.has_value()) {
    if (c.ndim() != 2 || a.ndim() != 2 || b.ndim() != 2 ||
        a.dtype() != DataType::kInt8 || b.dtype() != DataType::kInt8 ||
        as.dtype() != DataType::kFloat32 || bs.dtype() != DataType::kFloat32) {
      throw std::invalid_argument("unsupported Ascend I8Gemm operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    for (auto &kv : cache_) {
      kv.second.c_cache.release();
      kv.second.a_cache.release();
      kv.second.as_cache.release();
      kv.second.b_cache.release();
      kv.second.bs_cache.release();
      kv.second.bias_cache.release();
    }
    cache_.clear();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                  const Tensor bs,
                  const std::optional<Tensor> bias) const override {
    const int64_t m = static_cast<int64_t>(c.shape()[0]);
    const int64_t n = static_cast<int64_t>(c.shape()[1]);
    const int64_t k = static_cast<int64_t>(a.shape()[1]);
    auto key = std::make_tuple(m, n, k);
    auto it = cache_.find(key);
    if (it == cache_.end()) {
      Slot slot;
      slot.c_cache = ascend::AclTensorCache(std::vector<int64_t>{m, n},
                                            ascend::ToAclDtype(c.dtype()), nullptr);
      slot.a_cache = ascend::AclTensorCache(std::vector<int64_t>{m, k}, ACL_INT8, nullptr);
      slot.as_cache = ascend::AclTensorCache(std::vector<int64_t>{m}, ACL_FLOAT, nullptr);
      slot.b_cache = ascend::AclTensorCache(std::vector<int64_t>{n, k}, ACL_INT8, nullptr);
      slot.bs_cache = ascend::AclTensorCache(std::vector<int64_t>{n}, ACL_FLOAT, nullptr);
      if (has_bias_) {
        slot.bias_cache = ascend::AclTensorCache(std::vector<int64_t>{n},
                                                 ascend::ToAclDtype(bias->dtype()), nullptr);
      }
      it = cache_.emplace(key, std::move(slot)).first;
    }
    Slot &s = it->second;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_c = s.c_cache.get(c.data());
    auto t_a = s.a_cache.get(const_cast<void *>(a.data()));
    auto t_as = s.as_cache.get(const_cast<void *>(as.data()));
    auto t_b = s.b_cache.get(const_cast<void *>(b.data()));
    auto t_bs = s.bs_cache.get(const_cast<void *>(bs.data()));
    aclTensor *t_bias = nullptr;
    if (has_bias_ && bias.has_value()) {
      t_bias = s.bias_cache.get(const_cast<void *>(bias->data()));
    }

    if (s.executor == nullptr) {
      const int64_t group_size = 0;
      // x2 按 [n, k] 存储，transposeX2=true 表示按 [k, n] 参与计算。
      aclnnQuantMatmulV5GetWorkspaceSize(t_a, t_b, t_as, t_bs, nullptr, nullptr,
                                         nullptr, nullptr, t_bias, false, true,
                                         group_size, t_c, &s.ws_size, &s.executor);
      aclSetAclOpExecutorRepeatable(s.executor);
    } else {
      aclSetInputTensorAddr(s.executor, 0, t_a, const_cast<void *>(a.data()));
      aclSetInputTensorAddr(s.executor, 1, t_b, const_cast<void *>(b.data()));
      aclSetInputTensorAddr(s.executor, 2, t_as, const_cast<void *>(as.data()));
      aclSetInputTensorAddr(s.executor, 3, t_bs, const_cast<void *>(bs.data()));
      if (has_bias_ && bias.has_value()) {
        aclSetInputTensorAddr(s.executor, 8, t_bias, const_cast<void *>(bias->data()));
      }
      aclSetOutputTensorAddr(s.executor, 0, t_c, c.data());
    }
    auto &arena = ascend::GetWorkspacePool().Ensure(stream, s.ws_size);
    aclnnQuantMatmulV5(arena.buf, s.ws_size, s.executor, stream);
  }

 private:
  struct Slot {
    ascend::AclTensorCache c_cache;
    ascend::AclTensorCache a_cache;
    ascend::AclTensorCache as_cache;
    ascend::AclTensorCache b_cache;
    ascend::AclTensorCache bs_cache;
    ascend::AclTensorCache bias_cache;
    mutable aclOpExecutor *executor{nullptr};
    uint64_t ws_size{0};
  };

  mutable std::map<std::tuple<int64_t, int64_t, int64_t>, Slot> cache_;
  bool has_bias_{false};
};

}  // namespace infini::ops

#endif
