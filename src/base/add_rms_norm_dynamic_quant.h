#ifndef INFINI_OPS_BASE_ADD_RMS_NORM_DYNAMIC_QUANT_H_
#define INFINI_OPS_BASE_ADD_RMS_NORM_DYNAMIC_QUANT_H_

#include <cassert>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused residual add + RMSNorm + per-token dynamic INT8 quantization.
// Inputs/outputs are flattened 2D [rows, cols]: x_out = x1 + x2,
// packed = quantize(RMSNorm(x_out, gamma, eps)), scale is [rows, 1].
class AddRmsNormDynamicQuant : public Operator<AddRmsNormDynamicQuant> {
 public:
  AddRmsNormDynamicQuant(const Tensor x1, const Tensor x2, const Tensor gamma,
                         Tensor packed, Tensor x_out, Tensor scale,
                         double epsilon)
      : x1_shape_{x1.shape()},
        x1_strides_{x1.strides()},
        gamma_shape_{gamma.shape()},
        gamma_strides_{gamma.strides()},
        dtype_{x1.dtype()},
        rows_{x1.ndim() == 2 ? x1.size(0) : 0},
        cols_{x1.ndim() == 2 ? x1.size(1) : 0},
        epsilon_{epsilon} {
    assert(x1.ndim() == 2 && x2.ndim() == 2 && gamma.ndim() == 1 &&
           "AddRmsNormDynamicQuant requires [rows, cols] inputs and 1D gamma");
    assert(x1.shape() == x2.shape() && packed.shape() == x1.shape() &&
           x_out.shape() == x1.shape() &&
           "AddRmsNormDynamicQuant tensor shapes differ");
    assert(scale.ndim() == 2 && scale.size(0) == rows_ &&
           scale.size(1) == 1 && gamma.size(0) == cols_ &&
           "AddRmsNormDynamicQuant scale/gamma shape differs");
    assert(x1.dtype() == x2.dtype() && x1.dtype() == gamma.dtype() &&
           x1.dtype() == x_out.dtype() &&
           (x1.dtype() == DataType::kBFloat16 ||
            x1.dtype() == DataType::kFloat16) &&
           "AddRmsNormDynamicQuant requires fp16/bf16 inputs");
    assert(packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 &&
           "AddRmsNormDynamicQuant output dtypes differ");
  }

  virtual void operator()(const Tensor x1, const Tensor x2, const Tensor gamma,
                          Tensor packed, Tensor x_out, Tensor scale,
                          double epsilon) const = 0;

 protected:
  Tensor::Shape x1_shape_;
  Tensor::Strides x1_strides_;
  Tensor::Shape gamma_shape_;
  Tensor::Strides gamma_strides_;
  DataType dtype_;
  int64_t rows_{0};
  int64_t cols_{0};
  double epsilon_{1e-6};
};

}  // namespace infini::ops

#endif
