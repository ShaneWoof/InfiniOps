#pragma once
#include "operator.h"
namespace infini::ops {
class SwigluQuant : public Operator<SwigluQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;
  SwigluQuant(const Tensor gate_up, const Tensor counts, Tensor packed,
              Tensor scale) {}
  virtual void operator()(const Tensor gate_up, const Tensor counts,
                          Tensor packed, Tensor scale) const = 0;
};
}  // namespace infini::ops
