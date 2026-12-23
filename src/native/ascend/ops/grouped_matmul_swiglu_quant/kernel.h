#ifndef INFINI_OPS_ASCEND_GROUPED_MATMUL_SWIGLU_QUANT_KERNEL_H_
#define INFINI_OPS_ASCEND_GROUPED_MATMUL_SWIGLU_QUANT_KERNEL_H_

#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz.h"
#include "base/grouped_matmul_swiglu_quant.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

namespace {

std::vector<int64_t> swiglu_quant_nz_storage_shape(const Tensor& weight) {
  return std::vector<int64_t>(weight.shape().begin(), weight.shape().end());
}

Tensor swiglu_quant_nd_weight_view(const Tensor& weight) {
  return Tensor{const_cast<void*>(weight.data()),
                {weight.shape()[0],
                 static_cast<size_t>(weight.shape()[2]) * 16,
                 static_cast<size_t>(weight.shape()[1]) * 32},
                weight.dtype()};
}

}  // namespace

template <>
class Operator<GroupedMatmulSwigluQuant, Device::Type::kAscend, 0>
    : public GroupedMatmulSwigluQuant {
 public:
  static bool supports(Tensor output, Tensor output_scale, const Tensor x,
                       const Tensor weight, const Tensor weight_scale,
                       const Tensor x_scale, const Tensor group_list) {
    const bool scale_dtype_ok =
        weight_scale.dtype() == DataType::kFloat32 ||
        weight_scale.dtype() == DataType::kBFloat16 ||
        weight_scale.dtype() == DataType::kFloat16;
    if (!(x.device().type() == Device::Type::kAscend &&
          x.dtype() == DataType::kInt8 && x.ndim() == 2 &&
          x.IsContiguous() && weight.device() == x.device() &&
          weight.dtype() == DataType::kInt8 && weight.ndim() == 5 &&
          weight.IsContiguous() && weight_scale.device() == x.device() &&
          scale_dtype_ok && weight_scale.ndim() == 2 &&
          weight_scale.IsContiguous() && x_scale.device() == x.device() &&
          x_scale.dtype() == DataType::kFloat32 && x_scale.ndim() == 1 &&
          x_scale.IsContiguous() && group_list.device() == x.device() &&
          group_list.dtype() == DataType::kInt64 && group_list.ndim() == 1 &&
          group_list.IsContiguous() && output.device() == x.device() &&
          output.dtype() == DataType::kInt8 && output.ndim() == 2 &&
          output.IsContiguous() && output_scale.device() == x.device() &&
          output_scale.dtype() == DataType::kFloat32 &&
          output_scale.ndim() == 1 && output_scale.IsContiguous())) {
      return false;
    }
    const size_t experts = weight.shape()[0];
    const size_t n = static_cast<size_t>(weight.shape()[1]) * 32;
    const size_t k = static_cast<size_t>(weight.shape()[2]) * 16;
    if (weight.shape()[3] != 16 || weight.shape()[4] != 32) return false;
    return x.size(1) == k && output.size(0) == x.size(0) &&
           output.size(1) == n / 2 && weight_scale.size(0) == experts &&
           weight_scale.size(1) == n && x_scale.size(0) == x.size(0) &&
           output_scale.size(0) == x.size(0) &&
           group_list.size(0) == experts;
  }

  Operator(Tensor output, Tensor output_scale, const Tensor x,
           const Tensor weight, const Tensor weight_scale,
           const Tensor x_scale, const Tensor group_list)
      : GroupedMatmulSwigluQuant(output, output_scale, x, weight, weight_scale,
                                 x_scale, group_list),
        output_cache_(output),
        output_scale_cache_(output_scale),
        x_cache_(x),
        weight_cache_(swiglu_quant_nd_weight_view(weight), false,
                      swiglu_quant_nz_storage_shape(weight),
                      ACL_FORMAT_FRACTAL_NZ),
        weight_scale_cache_(weight_scale),
        x_scale_cache_(x_scale),
        group_list_cache_(group_list) {
    if (!supports(output, output_scale, x, weight, weight_scale, x_scale,
                  group_list)) {
      throw std::invalid_argument(
          "unsupported Ascend GroupedMatmulSwigluQuant operands");
    }
    t_output_ = output_cache_.get(output.data());
    t_output_scale_ = output_scale_cache_.get(output_scale.data());
    t_x_ = x_cache_.get(const_cast<void*>(x.data()));
    t_weight_ = weight_cache_.get(const_cast<void*>(weight.data()));
    t_weight_scale_ =
        weight_scale_cache_.get(const_cast<void*>(weight_scale.data()));
    t_x_scale_ = x_scale_cache_.get(const_cast<void*>(x_scale.data()));
    t_group_list_ =
        group_list_cache_.get(const_cast<void*>(group_list.data()));
    ascend::CheckAcl(
        aclnnGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize(
            t_x_, t_weight_, nullptr, nullptr, t_weight_scale_, t_x_scale_,
            t_group_list_, t_output_, t_output_scale_, nullptr, &workspace_size_,
            &executor_),
        "GroupedMatmulSwigluQuant workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "GroupedMatmulSwigluQuant repeatable executor");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    output_cache_.release();
    output_scale_cache_.release();
    x_cache_.release();
    weight_cache_.release();
    weight_scale_cache_.release();
    x_scale_cache_.release();
    group_list_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor output, Tensor output_scale, const Tensor x,
                  const Tensor weight, const Tensor weight_scale,
                  const Tensor x_scale, const Tensor group_list) const override {
    auto* t_output = output_cache_.get(output.data());
    auto* t_output_scale = output_scale_cache_.get(output_scale.data());
    auto* t_x = x_cache_.get(const_cast<void*>(x.data()));
    auto* t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
    auto* t_weight_scale =
        weight_scale_cache_.get(const_cast<void*>(weight_scale.data()));
    auto* t_x_scale = x_scale_cache_.get(const_cast<void*>(x_scale.data()));
    auto* t_group_list =
        group_list_cache_.get(const_cast<void*>(group_list.data()));
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 0, t_x,
                              const_cast<void*>(x.data())),
        "GroupedMatmulSwigluQuant x address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 1, t_weight,
                              const_cast<void*>(weight.data())),
        "GroupedMatmulSwigluQuant weight address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 4, t_weight_scale,
                              const_cast<void*>(weight_scale.data())),
        "GroupedMatmulSwigluQuant weight scale address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 5, t_x_scale,
                              const_cast<void*>(x_scale.data())),
        "GroupedMatmulSwigluQuant x scale address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 6, t_group_list,
                              const_cast<void*>(group_list.data())),
        "GroupedMatmulSwigluQuant group list address update");
    ascend::CheckAcl(
        aclSetOutputTensorAddr(executor_, 0, t_output, output.data()),
        "GroupedMatmulSwigluQuant output address update");
    ascend::CheckAcl(
        aclSetOutputTensorAddr(executor_, 1, t_output_scale,
                               output_scale.data()),
        "GroupedMatmulSwigluQuant output scale address update");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "grouped_matmul_swiglu_quant");
    ascend::CheckAcl(aclnnGroupedMatmulSwigluQuantWeightNZ(
                         arena.buf, workspace_size_, executor_, stream),
                     "GroupedMatmulSwigluQuant execution");
  }

 private:
  mutable ascend::AclTensorCache output_cache_;
  mutable ascend::AclTensorCache output_scale_cache_;
  mutable ascend::AclTensorCache x_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable ascend::AclTensorCache weight_scale_cache_;
  mutable ascend::AclTensorCache x_scale_cache_;
  mutable ascend::AclTensorCache group_list_cache_;
  aclTensor* t_output_{nullptr};
  aclTensor* t_output_scale_{nullptr};
  aclTensor* t_x_{nullptr};
  aclTensor* t_weight_{nullptr};
  aclTensor* t_weight_scale_{nullptr};
  aclTensor* t_x_scale_{nullptr};
  aclTensor* t_group_list_{nullptr};
  mutable aclOpExecutor* executor_{nullptr};
  uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
