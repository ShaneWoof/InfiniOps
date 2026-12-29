#ifndef INFINI_OPS_BASE_ROPE_COS_SIN_GATHER_H_
#define INFINI_OPS_BASE_ROPE_COS_SIN_GATHER_H_

#include <cstdint>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Gather per-token cosine and sine rows from the packed [max_seq, rotary_dim]
// RoPE cache into full-width [num_tokens, head_dim] tables (for CANN ops that
// consume per-token cos/sin instead of a cache + positions).
class RopeCosSinGather : public Operator<RopeCosSinGather> {
 public:
  static constexpr bool kAutomaticDefault = true;

  RopeCosSinGather(Tensor cos_out, Tensor sin_out, const Tensor cos_sin_cache,
                   const Tensor positions)
      : cos_sin_cache_(cos_sin_cache), positions_(positions) {}

  virtual void operator()(Tensor cos_out, Tensor sin_out,
                          const Tensor cos_sin_cache,
                          const Tensor positions) const = 0;

 protected:
  const Tensor cos_sin_cache_;
  const Tensor positions_;
};

}  // namespace infini::ops

#endif
