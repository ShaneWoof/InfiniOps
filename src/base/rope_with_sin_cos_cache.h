#ifndef INFINI_OPS_BASE_ROPE_WITH_SIN_COS_CACHE_H_
#define INFINI_OPS_BASE_ROPE_WITH_SIN_COS_CACHE_H_

#include <cassert>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Out-of-place RoPE using a packed [cos, sin] cache. Mirrors CANN
// aclnnRopeWithSinCosCache: query/key inputs may be non-contiguous 2D tensors
// (num_tokens, heads * head_size); outputs must be contiguous.
class RopeWithSinCosCache : public Operator<RopeWithSinCosCache> {
 public:
  RopeWithSinCosCache(const Tensor positions, const Tensor query_in,
                      const Tensor key_in, const Tensor cos_sin_cache,
                      int64_t head_size, bool is_neox,
                      Tensor query_out, Tensor key_out)
      : positions_shape_{positions.shape()},
        query_shape_{query_in.shape()},
        key_shape_{key_in.shape()},
        cos_sin_cache_shape_{cos_sin_cache.shape()},
        positions_strides_{positions.strides()},
        query_strides_{query_in.strides()},
        key_strides_{key_in.strides()},
        cos_sin_cache_strides_{cos_sin_cache.strides()},
        positions_type_{positions.dtype()},
        query_type_{query_in.dtype()},
        key_type_{key_in.dtype()},
        cos_sin_cache_type_{cos_sin_cache.dtype()},
        num_tokens_{positions.numel()},
        head_size_{head_size},
        is_neox_{is_neox} {
    assert(positions.ndim() == 1 && "RopeWithSinCosCache requires 1D positions");
    assert(positions_type_ == DataType::kInt64 &&
           "RopeWithSinCosCache requires int64 positions");
    assert(positions.stride(-1) == 1 &&
           "RopeWithSinCosCache requires contiguous positions");
    assert(query_in.ndim() == 2 && key_in.ndim() == 2 &&
           "RopeWithSinCosCache requires 2D query/key inputs");
    assert(query_out.ndim() == 2 && key_out.ndim() == 2 &&
           "RopeWithSinCosCache requires 2D query/key outputs");
    assert(query_in.shape() == query_out.shape() &&
           key_in.shape() == key_out.shape() &&
           "RopeWithSinCosCache input/output shapes must match");
    assert(query_in.dtype() == key_in.dtype() &&
           query_in.dtype() == query_out.dtype() &&
           query_in.dtype() == key_out.dtype() &&
           "RopeWithSinCosCache query/key dtypes must match");
    assert((query_type_ == DataType::kFloat16 ||
            query_type_ == DataType::kBFloat16 ||
            query_type_ == DataType::kFloat32) &&
           "RopeWithSinCosCache supports fp16/bf16/fp32 query");
    assert(query_in.stride(-1) == 1 && key_in.stride(-1) == 1 &&
           "RopeWithSinCosCache requires contiguous head dimensions");
    assert(query_out.IsContiguous() && key_out.IsContiguous() &&
           "RopeWithSinCosCache requires contiguous outputs");
    assert(cos_sin_cache.ndim() == 2 && cos_sin_cache.IsContiguous() &&
           "RopeWithSinCosCache requires a contiguous 2D cache");
    assert(cos_sin_cache_type_ == query_type_ &&
           "RopeWithSinCosCache cache dtype must match query");
    assert(head_size_ > 0 && query_in.size(1) % head_size_ == 0 &&
           key_in.size(1) % head_size_ == 0 &&
           "RopeWithSinCosCache hidden sizes must be divisible by head_size");
    assert(cos_sin_cache.size(1) <= head_size_ &&
           "RopeWithSinCosCache rotary dim exceeds head_size");
  }

  virtual void operator()(const Tensor positions, const Tensor query_in,
                          const Tensor key_in, const Tensor cos_sin_cache,
                          int64_t head_size, bool is_neox,
                          Tensor query_out, Tensor key_out) const = 0;

 protected:
  Tensor::Shape positions_shape_;
  Tensor::Shape query_shape_;
  Tensor::Shape key_shape_;
  Tensor::Shape cos_sin_cache_shape_;
  Tensor::Strides positions_strides_;
  Tensor::Strides query_strides_;
  Tensor::Strides key_strides_;
  Tensor::Strides cos_sin_cache_strides_;
  DataType positions_type_;
  DataType query_type_;
  DataType key_type_;
  DataType cos_sin_cache_type_;
  Tensor::Size num_tokens_{0};
  int64_t head_size_{0};
  bool is_neox_{false};
};

}  // namespace infini::ops

#endif
