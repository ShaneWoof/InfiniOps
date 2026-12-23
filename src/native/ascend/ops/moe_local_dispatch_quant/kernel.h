#pragma once

#include <memory>
#include <stdexcept>

#include "aclnnop/aclnn_moe_init_routing_v3.h"
#include "base/moe_local_dispatch_quant.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeLocalDispatchQuant, Device::Type::kAscend, 0>
    : public MoeLocalDispatchQuant {
 public:
  Operator(const Tensor tokens, const Tensor ids, int64_t expert_count,
           int64_t first_expert, Tensor expanded_x, Tensor expanded_row_idx,
           Tensor expert_tokens_count, Tensor dynamic_quant_scale)
      : MoeLocalDispatchQuant(tokens, ids, expert_count, first_expert,
                              expanded_x, expanded_row_idx,
                              expert_tokens_count, dynamic_quant_scale),
        tokens_(tokens),
        ids_(ids),
        expanded_x_(expanded_x),
        expanded_row_idx_(expanded_row_idx),
        expert_tokens_count_(expert_tokens_count),
        dynamic_quant_scale_(dynamic_quant_scale) {
    const int64_t local_experts = static_cast<int64_t>(expert_tokens_count.size(0));
    if (tokens.device().type() != Device::Type::kAscend ||
        tokens.dtype() != DataType::kBFloat16 || tokens.ndim() != 2 ||
        !tokens.IsContiguous() || ids.device() != tokens.device() ||
        ids.dtype() != DataType::kInt32 || ids.ndim() != 2 || !ids.IsContiguous() ||
        tokens.size(0) != ids.size(0) || first_expert < 0 || local_experts <= 0 ||
        first_expert + local_experts > expert_count ||
        expanded_x.device() != tokens.device() ||
        expanded_x.dtype() != DataType::kInt8 || !expanded_x.IsContiguous() ||
        expanded_x.shape() != Tensor::Shape{ids.numel(), tokens.size(1)} ||
        expanded_row_idx.device() != tokens.device() ||
        expanded_row_idx.dtype() != DataType::kInt32 || !expanded_row_idx.IsContiguous() ||
        expanded_row_idx.shape() != Tensor::Shape{ids.numel()} ||
        expert_tokens_count.device() != tokens.device() ||
        expert_tokens_count.dtype() != DataType::kInt64 || !expert_tokens_count.IsContiguous() ||
        expert_tokens_count.ndim() != 1 ||
        dynamic_quant_scale.device() != tokens.device() ||
        dynamic_quant_scale.dtype() != DataType::kFloat32 ||
        !dynamic_quant_scale.IsContiguous() ||
        dynamic_quant_scale.shape() != Tensor::Shape{ids.numel()}) {
      throw std::invalid_argument(
          "unsupported Ascend MoeLocalDispatchQuant operands");
    }
    int64_t range[] = {first_expert, first_expert + local_experts};
    active_range_ = aclCreateIntArray(range, 2);
    if (!active_range_) {
      throw std::runtime_error("cannot create Ascend MoE local expert range");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    if (active_range_) aclDestroyIntArray(active_range_);
    tokens_.release();
    ids_.release();
    expanded_x_.release();
    expanded_row_idx_.release();
    expert_tokens_count_.release();
    dynamic_quant_scale_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor tokens, const Tensor ids, int64_t expert_count,
                  int64_t first_expert, Tensor expanded_x,
                  Tensor expanded_row_idx, Tensor expert_tokens_count,
                  Tensor dynamic_quant_scale) const override {
    auto* tokens_desc = tokens_.get(const_cast<void*>(tokens.data()));
    auto* ids_desc = ids_.get(const_cast<void*>(ids.data()));
    auto* expanded_x_desc =
        expanded_x_.get(const_cast<void*>(expanded_x.data()));
    auto* expanded_row_idx_desc =
        expanded_row_idx_.get(const_cast<void*>(expanded_row_idx.data()));
    auto* counts_desc =
        expert_tokens_count_.get(const_cast<void*>(expert_tokens_count.data()));
    auto* scale_desc =
        dynamic_quant_scale_.get(const_cast<void*>(dynamic_quant_scale.data()));
    (void)first_expert;
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const int64_t assignments = static_cast<int64_t>(ids.numel());
    // quantMode=1: int8 dynamic per-token quantization; rowIdxType=0 (GATHER):
    // expandedRowIdx[source] = compact local sorted row (or -1).
    ascend::CheckAcl(
        aclnnMoeInitRoutingV3GetWorkspaceSize(
            tokens_desc, ids_desc, nullptr, nullptr, assignments, 0,
            expert_count, 0, /*expertTokensNumType=*/1, /*flag=*/true,
            /*quantMode=*/1, active_range_, /*rowIdxType=*/0,
            expanded_x_desc, expanded_row_idx_desc, counts_desc, scale_desc,
            &bytes, &executor),
        "MoeLocalDispatchQuant workspace query");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, bytes, "moe_local_dispatch_quant");
    ascend::CheckAcl(
        aclnnMoeInitRoutingV3(arena.buf, bytes, executor, stream),
        "MoeLocalDispatchQuant execution");
  }

 private:
  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache ids_;
  mutable ascend::AclTensorCache expanded_x_;
  mutable ascend::AclTensorCache expanded_row_idx_;
  mutable ascend::AclTensorCache expert_tokens_count_;
  mutable ascend::AclTensorCache dynamic_quant_scale_;
  mutable aclIntArray* active_range_{nullptr};
};

}  // namespace infini::ops
