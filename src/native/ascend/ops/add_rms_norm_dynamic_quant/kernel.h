#ifndef INFINI_OPS_ASCEND_ADD_RMS_NORM_DYNAMIC_QUANT_KERNEL_H_
#define INFINI_OPS_ASCEND_ADD_RMS_NORM_DYNAMIC_QUANT_KERNEL_H_

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_dynamic_quant_v2.h"
#include "base/add_rms_norm_dynamic_quant.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<AddRmsNormDynamicQuant, Device::Type::kAscend, 0>
    : public AddRmsNormDynamicQuant {
 public:
  Operator(const Tensor x1, const Tensor x2, const Tensor gamma,
           Tensor packed, Tensor x_out, Tensor scale, double epsilon)
      : AddRmsNormDynamicQuant(x1, x2, gamma, packed, x_out, scale, epsilon),
        x1_cache_(Tensor{const_cast<void*>(x1.data()), x1_shape_, x1.dtype(),
                         x1.device(), x1_strides_}),
        x2_cache_(Tensor{const_cast<void*>(x2.data()), x1_shape_, x2.dtype(),
                         x2.device(), x2.strides()}),
        gamma_cache_(Tensor{const_cast<void*>(gamma.data()), gamma_shape_,
                            gamma.dtype(), gamma.device(), gamma_strides_}),
        packed_cache_(Tensor{packed.data(), packed.shape(), packed.dtype(),
                             packed.device(), packed.strides()}),
        xout_cache_(Tensor{x_out.data(), x_out.shape(), x_out.dtype(),
                           x_out.device(), x_out.strides()}),
        scale_cache_(std::vector<int64_t>{rows_}, ACL_FLOAT, nullptr),
        dummy_y2_cache_(std::vector<int64_t>{1}, ACL_INT8, nullptr),
        dummy_s2_cache_(std::vector<int64_t>{1}, ACL_FLOAT, nullptr) {
    if (x1.device().type() != Device::Type::kAscend ||
        x2.device() != x1.device() || gamma.device() != x1.device() ||
        packed.device() != x1.device() || x_out.device() != x1.device() ||
        scale.device() != x1.device()) {
      throw std::invalid_argument(
          "AddRmsNormDynamicQuant requires all tensors on one Ascend device");
    }
    if (!x1.IsContiguous() || !x2.IsContiguous() || !gamma.IsContiguous() ||
        !packed.IsContiguous() || !x_out.IsContiguous() ||
        !scale.IsContiguous()) {
      throw std::invalid_argument(
          "AddRmsNormDynamicQuant requires contiguous tensors");
    }
    ascend::CheckAcl(aclrtMalloc(&dummy_y2_, 64, ACL_MEM_MALLOC_HUGE_FIRST),
                     "AddRmsNormDynamicQuant y2 dummy allocation");
    ascend::CheckAcl(aclrtMalloc(&dummy_s2_, 64, ACL_MEM_MALLOC_HUGE_FIRST),
                     "AddRmsNormDynamicQuant scale2 dummy allocation");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    x1_cache_.release();
    x2_cache_.release();
    gamma_cache_.release();
    packed_cache_.release();
    xout_cache_.release();
    scale_cache_.release();
    dummy_y2_cache_.release();
    dummy_s2_cache_.release();
    if (dummy_y2_) (void)aclrtFree(dummy_y2_);
    if (dummy_s2_) (void)aclrtFree(dummy_s2_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor x1, const Tensor x2, const Tensor gamma,
                  Tensor packed, Tensor x_out, Tensor scale,
                  double epsilon) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    auto* t_x1 = x1_cache_.get(const_cast<void*>(x1.data()));
    auto* t_x2 = x2_cache_.get(const_cast<void*>(x2.data()));
    auto* t_gamma = gamma_cache_.get(const_cast<void*>(gamma.data()));
    auto* t_packed = packed_cache_.get(packed.data());
    auto* t_xout = xout_cache_.get(x_out.data());
    auto* t_scale = scale_cache_.get(scale.data());
    auto* t_y2 = dummy_y2_cache_.get(dummy_y2_);
    auto* t_s2 = dummy_s2_cache_.get(dummy_s2_);

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAddRmsNormDynamicQuantV2GetWorkspaceSize(
        t_x1, t_x2, t_gamma, nullptr, nullptr, nullptr, epsilon, nullptr,
        t_packed, t_y2, t_xout, t_scale, t_s2, &workspace_size, &executor);
    ascend::CheckAcl(ret,
                     "aclnnAddRmsNormDynamicQuantV2GetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size, "add_rms_norm_dynamic_quant");
    ret = aclnnAddRmsNormDynamicQuantV2(arena.buf, workspace_size, executor,
                                        stream);
    ascend::CheckAcl(ret, "aclnnAddRmsNormDynamicQuantV2");
  }

 private:
  mutable ascend::AclTensorCache x1_cache_;
  mutable ascend::AclTensorCache x2_cache_;
  mutable ascend::AclTensorCache gamma_cache_;
  mutable ascend::AclTensorCache packed_cache_;
  mutable ascend::AclTensorCache xout_cache_;
  mutable ascend::AclTensorCache scale_cache_;
  mutable ascend::AclTensorCache dummy_y2_cache_;
  mutable ascend::AclTensorCache dummy_s2_cache_;
  void* dummy_y2_{nullptr};
  void* dummy_s2_{nullptr};
};

}  // namespace infini::ops

#endif
