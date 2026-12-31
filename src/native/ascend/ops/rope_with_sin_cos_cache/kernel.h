#ifndef INFINI_OPS_ASCEND_ROPE_WITH_SIN_COS_CACHE_KERNEL_H_
#define INFINI_OPS_ASCEND_ROPE_WITH_SIN_COS_CACHE_KERNEL_H_

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_rope_with_sin_cos_cache.h"
#include "base/rope_with_sin_cos_cache.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<RopeWithSinCosCache, Device::Type::kAscend, 0>
    : public RopeWithSinCosCache {
 public:
  Operator(const Tensor positions, const Tensor query_in, const Tensor key_in,
           const Tensor cos_sin_cache, int64_t head_size, bool is_neox,
           Tensor query_out, Tensor key_out)
      : RopeWithSinCosCache(positions, query_in, key_in, cos_sin_cache,
                            head_size, is_neox, query_out, key_out),
        positions_cache_(
            std::vector<int64_t>{static_cast<int64_t>(num_tokens_)},
            ascend::ToAclDtype(positions_type_), nullptr),
        query_in_cache_(Tensor{const_cast<void*>(query_in.data()),
                               query_shape_, query_in.dtype(),
                               query_in.device(), query_strides_}),
        key_in_cache_(Tensor{const_cast<void*>(key_in.data()), key_shape_,
                             key_in.dtype(), key_in.device(), key_strides_}),
        cache_cache_(
            std::vector<int64_t>{
                static_cast<int64_t>(cos_sin_cache.size(0)),
                static_cast<int64_t>(cos_sin_cache.size(1))},
            ascend::ToAclDtype(cos_sin_cache_type_), nullptr),
        query_out_cache_(
            std::vector<int64_t>{static_cast<int64_t>(num_tokens_),
                                 static_cast<int64_t>(query_shape_[1])},
            ascend::ToAclDtype(query_type_), nullptr),
        key_out_cache_(
            std::vector<int64_t>{static_cast<int64_t>(num_tokens_),
                                 static_cast<int64_t>(key_shape_[1])},
            ascend::ToAclDtype(query_type_), nullptr) {
    if (positions.device() != query_in.device() ||
        positions.device() != key_in.device() ||
        positions.device() != cos_sin_cache.device() ||
        positions.device() != query_out.device() ||
        positions.device() != key_out.device() ||
        positions.device().type() != Device::Type::kAscend) {
      throw std::invalid_argument(
          "RopeWithSinCosCache requires all tensors on one Ascend device");
    }
    const int64_t zero_section[3] = {0, 0, 0};
    mrope_zero_ = aclCreateIntArray(zero_section, 3);
    if (mrope_zero_ == nullptr) {
      throw std::runtime_error(
          "RopeWithSinCosCache mrope section creation failed");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    positions_cache_.release();
    query_in_cache_.release();
    key_in_cache_.release();
    cache_cache_.release();
    query_out_cache_.release();
    key_out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor positions, const Tensor query_in,
                  const Tensor key_in, const Tensor cos_sin_cache,
                  int64_t head_size, bool is_neox,
                  Tensor query_out, Tensor key_out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    auto* t_pos = positions_cache_.get(const_cast<void*>(positions.data()));
    auto* t_qin =
        query_in_cache_.get(const_cast<void*>(query_in.data()));
    auto* t_kin = key_in_cache_.get(const_cast<void*>(key_in.data()));
    auto* t_cache = cache_cache_.get(const_cast<void*>(cos_sin_cache.data()));
    auto* t_qout = query_out_cache_.get(query_out.data());
    auto* t_kout = key_out_cache_.get(key_out.data());

    if (!executor_) {
      auto ret = aclnnRopeWithSinCosCacheGetWorkspaceSize(
          t_pos, t_qin, t_kin, t_cache, mrope_zero_, head_size, is_neox, t_qout,
          t_kout, &workspace_size_, &executor_);
      ascend::CheckAcl(ret, "aclnnRopeWithSinCosCacheGetWorkspaceSize");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "aclSetAclOpExecutorRepeatable RopeWithSinCosCache");
    } else {
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 0, t_pos,
                                const_cast<void*>(positions.data())),
          "RopeWithSinCosCache positions address");
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 1, t_qin,
                                const_cast<void*>(query_in.data())),
          "RopeWithSinCosCache query address");
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 2, t_kin,
                                const_cast<void*>(key_in.data())),
          "RopeWithSinCosCache key address");
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 3, t_cache,
                                const_cast<void*>(cos_sin_cache.data())),
          "RopeWithSinCosCache cache address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, t_qout,
                                              query_out.data()),
                       "RopeWithSinCosCache query output address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 1, t_kout,
                                              key_out.data()),
                       "RopeWithSinCosCache key output address");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "rope_with_sin_cos_cache");
    auto ret =
        aclnnRopeWithSinCosCache(arena.buf, workspace_size_, executor_, stream);
    ascend::CheckAcl(ret, "aclnnRopeWithSinCosCache");
  }

 private:
  mutable ascend::AclTensorCache positions_cache_;
  mutable ascend::AclTensorCache query_in_cache_;
  mutable ascend::AclTensorCache key_in_cache_;
  mutable ascend::AclTensorCache cache_cache_;
  mutable ascend::AclTensorCache query_out_cache_;
  mutable ascend::AclTensorCache key_out_cache_;
  aclIntArray* mrope_zero_{nullptr};
  mutable aclOpExecutor* executor_{nullptr};
  mutable uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
