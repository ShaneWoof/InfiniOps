#pragma once
#include "operator.h"

namespace infini::ops {

// Split packed QKV, normalize Q/K, apply NeoX rotary embedding, and update
// the paged KV cache directly (when slot_mapping entries are non-negative).
class QkDecode : public Operator<QkDecode> {
 public:
  static constexpr bool kAutomaticDefault = true;
  QkDecode(const Tensor packed, const Tensor q_weight, const Tensor k_weight,
           const Tensor positions, const Tensor table, const Tensor slot_mapping,
           const Tensor key_cache, const Tensor value_cache, float eps,
           Tensor q, Tensor k, Tensor v) {}
  virtual void operator()(const Tensor packed, const Tensor q_weight,
                          const Tensor k_weight, const Tensor positions,
                          const Tensor table, const Tensor slot_mapping,
                          const Tensor key_cache, const Tensor value_cache,
                          float eps, Tensor q, Tensor k, Tensor v) const = 0;
};

}  // namespace infini::ops
