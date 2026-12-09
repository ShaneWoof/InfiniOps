#ifndef INFINI_OPS_ASCEND_PER_CHANNEL_QUANT_I8_KERNEL_H_
#define INFINI_OPS_ASCEND_PER_CHANNEL_QUANT_I8_KERNEL_H_

#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_dynamic_quant.h"
#include "base/per_channel_quant_i8.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// 激活的 per-token 动态 int8 量化（Ascend，基于 aclnnDynamicQuant）：
//   x      : bf16/fp16 [m, k]  输入激活
//   packed : int8      [m, k]  量化结果
//   scale  : float     [m, 1]  每个 token（行）的量化 scale
//
// executor/aclTensor 按 (m, k) 缓存：MoE 逐专家调用时 m 会变化，
// 复用不同 shape 的 executor 会用错误的 shape 计算，因此必须按 shape 分开缓存。
template <>
class Operator<PerChannelQuantI8, Device::Type::kAscend>
    : public PerChannelQuantI8 {
 public:
  Operator(const Tensor x, Tensor packed, Tensor scale)
      : PerChannelQuantI8(x, packed, scale) {
    if (packed.dtype() != DataType::kInt8 ||
        scale.dtype() != DataType::kFloat32) {
      throw std::invalid_argument("unsupported Ascend PerChannelQuantI8 operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    for (auto &kv : cache_) {
      kv.second.x_cache.release();
      kv.second.y_cache.release();
      kv.second.s_cache.release();
    }
    cache_.clear();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    const int64_t m = static_cast<int64_t>(packed.shape()[0]);
    const int64_t k = static_cast<int64_t>(packed.shape()[1]);
    auto key = std::make_tuple(m, k);
    auto it = cache_.find(key);
    if (it == cache_.end()) {
      Slot slot;
      slot.x_cache = ascend::AclTensorCache(std::vector<int64_t>{m, k},
                                            ascend::ToAclDtype(x.dtype()), nullptr);
      slot.y_cache = ascend::AclTensorCache(std::vector<int64_t>{m, k}, ACL_INT8, nullptr);
      slot.s_cache = ascend::AclTensorCache(std::vector<int64_t>{m}, ACL_FLOAT, nullptr);
      it = cache_.emplace(key, std::move(slot)).first;
    }
    Slot &s = it->second;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_x = s.x_cache.get(const_cast<void *>(x.data()));
    auto t_y = s.y_cache.get(const_cast<void *>(packed.data()));
    auto t_s = s.s_cache.get(const_cast<void *>(scale.data()));

    if (s.executor == nullptr) {
      // smoothScales 为可选输入，这里不启用（纯 per-token 动态量化）。
      aclnnDynamicQuantGetWorkspaceSize(t_x, nullptr, t_y, t_s, &s.ws_size, &s.executor);
      aclSetAclOpExecutorRepeatable(s.executor);
    } else {
      aclSetInputTensorAddr(s.executor, 0, t_x, const_cast<void *>(x.data()));
      aclSetOutputTensorAddr(s.executor, 0, t_y, packed.data());
      aclSetOutputTensorAddr(s.executor, 1, t_s, scale.data());
    }

    if (s.ws_size > 0) {
      auto &arena = ascend::GetWorkspacePool().Ensure(stream, s.ws_size);
      aclnnDynamicQuant(arena.buf, s.ws_size, s.executor, stream);
    } else {
      aclnnDynamicQuant(nullptr, 0, s.executor, stream);
    }
  }

 private:
  struct Slot {
    ascend::AclTensorCache x_cache;
    ascend::AclTensorCache y_cache;
    ascend::AclTensorCache s_cache;
    mutable aclOpExecutor *executor{nullptr};
    uint64_t ws_size{0};
  };

  mutable std::map<std::tuple<int64_t, int64_t>, Slot> cache_;
};

}  // namespace infini::ops

#endif
