#pragma once
#include "operator.h"
namespace infini::ops {
class MoeLocalDispatchQuant : public Operator<MoeLocalDispatchQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;
  MoeLocalDispatchQuant(const Tensor tokens, const Tensor ids,
                        int64_t expert_count, int64_t first_expert,
                        Tensor expanded_x, Tensor expanded_row_idx,
                        Tensor expert_tokens_count,
                        Tensor dynamic_quant_scale) {}
  virtual void operator()(const Tensor tokens, const Tensor ids,
                          int64_t expert_count, int64_t first_expert,
                          Tensor expanded_x, Tensor expanded_row_idx,
                          Tensor expert_tokens_count,
                          Tensor dynamic_quant_scale) const = 0;
};
}  // namespace infini::ops
