#ifndef INFINI_OPS_BASE_QKV_RMS_NORM_ROPE_H_
#define INFINI_OPS_BASE_QKV_RMS_NORM_ROPE_H_

#include <cstdint>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Fused QKV RMSNorm (Q and K only) + RoPE + KV-cache update.
// The cache tensors are only used to satisfy the CANN PA_NZ ABI; when the
// index tensor contains negative entries the kernel skips cache writes and
// writes the rotated K/V rows to k_out/v_out instead.
class QkvRmsNormRope : public Operator<QkvRmsNormRope> {
 public:
  static constexpr bool kAutomaticDefault = true;

  QkvRmsNormRope(Tensor q_out, Tensor k_out, Tensor v_out, const Tensor qkv,
                 const Tensor q_gamma, const Tensor k_gamma, const Tensor cos,
                 const Tensor sin, const Tensor index, const Tensor k_cache,
                 const Tensor v_cache, int64_t q_heads, int64_t kv_heads,
                 int64_t head_dim, double epsilon) {}

  virtual void operator()(Tensor q_out, Tensor k_out, Tensor v_out,
                          const Tensor qkv, const Tensor q_gamma,
                          const Tensor k_gamma, const Tensor cos,
                          const Tensor sin, const Tensor index,
                          const Tensor k_cache, const Tensor v_cache,
                          int64_t q_heads, int64_t kv_heads,
                          int64_t head_dim, double epsilon) const = 0;
};

}  // namespace infini::ops

#endif
