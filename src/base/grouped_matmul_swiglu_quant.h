#ifndef INFINI_OPS_BASE_GROUPED_MATMUL_SWIGLU_QUANT_H_
#define INFINI_OPS_BASE_GROUPED_MATMUL_SWIGLU_QUANT_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class GroupedMatmulSwigluQuant
    : public Operator<GroupedMatmulSwigluQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;

  GroupedMatmulSwigluQuant(Tensor output, Tensor output_scale, const Tensor x,
                           const Tensor weight, const Tensor weight_scale,
                           const Tensor x_scale, const Tensor group_list) {}

  virtual void operator()(Tensor output, Tensor output_scale, const Tensor x,
                          const Tensor weight, const Tensor weight_scale,
                          const Tensor x_scale, const Tensor group_list) const = 0;
};

}  // namespace infini::ops

#endif
