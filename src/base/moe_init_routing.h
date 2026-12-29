#ifndef INFINI_OPS_BASE_MOE_INIT_ROUTING_H_
#define INFINI_OPS_BASE_MOE_INIT_ROUTING_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MoeInitRouting : public Operator<MoeInitRouting> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeInitRouting(Tensor expanded_x, Tensor expanded_row_idx,
                 Tensor expert_tokens_count, const Tensor x,
                 const Tensor expert_idx) {}

  virtual void operator()(Tensor expanded_x, Tensor expanded_row_idx,
                          Tensor expert_tokens_count, const Tensor x,
                          const Tensor expert_idx) const = 0;
};

}  // namespace infini::ops

#endif
