#ifndef INFINI_OPS_ASCEND_SWIGLU_QUANT_KERNEL_H_
#define INFINI_OPS_ASCEND_SWIGLU_QUANT_KERNEL_H_

#include <algorithm>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_swiglu_quant.h"
#include "base/swiglu_quant.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SwigluQuant, Device::Type::kAscend, 0>
    : public SwigluQuant {
 public:
  static bool supports(const Tensor gate_up, const Tensor counts,
                       const Tensor packed, const Tensor scale) {
    const bool empty_counts = counts.ndim() == 1 &&
                              counts.dtype() == DataType::kInt64 &&
                              counts.numel() == 0 &&
                              counts.device() == gate_up.device();
    if (gate_up.device().type() != Device::Type::kAscend ||
        gate_up.ndim() != 2 || gate_up.size(0) == 0 ||
        gate_up.size(1) == 0 || gate_up.size(1) % 2 != 0 ||
        (!empty_counts &&
         (counts.device() != gate_up.device() ||
          counts.dtype() != DataType::kInt64 || counts.ndim() != 1 ||
          counts.numel() == 0 || !counts.IsContiguous()))) {
      return false;
    }
    const auto cols = gate_up.size(1) / 2;
    return cols % 16 == 0 &&
           (gate_up.dtype() == DataType::kFloat16 ||
            gate_up.dtype() == DataType::kBFloat16) &&
           gate_up.IsContiguous() && packed.device() == gate_up.device() &&
           packed.dtype() == DataType::kInt8 && packed.ndim() == 2 &&
           packed.shape() == Tensor::Shape{gate_up.size(0), cols} &&
           packed.IsContiguous() && scale.device() == gate_up.device() &&
           scale.dtype() == DataType::kFloat32 && scale.ndim() == 2 &&
           scale.shape() == Tensor::Shape{gate_up.size(0), 1} &&
           scale.IsContiguous();
  }

  Operator(const Tensor gate_up, const Tensor counts, const Tensor packed,
           const Tensor scale)
      : SwigluQuant(gate_up, counts, packed, scale),
        rows_(static_cast<int64_t>(gate_up.size(0))),
        cols_(static_cast<int64_t>(gate_up.size(1) / 2)),
        count_groups_(static_cast<int64_t>(counts.numel())),
        dtype_code_(gate_up.dtype() == DataType::kFloat16 ? 0 : 1) {
    if (!supports(gate_up, counts, packed, scale)) {
      throw std::invalid_argument("unsupported Ascend SwigluQuant operands");
    }
    int32_t device_id = 0;
    int64_t vector_cores = 1;
    ascend::CheckAcl(aclrtGetDevice(&device_id),
                     "SwigluQuant device query");
    ascend::CheckAcl(
        aclrtGetDeviceInfo(static_cast<uint32_t>(device_id),
                           ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores),
        "SwigluQuant vector core query");
    const int64_t cores = std::max<int64_t>(1, vector_cores);
    block_dim_ = static_cast<uint32_t>(std::min<int64_t>(rows_, cores));
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor gate_up, const Tensor counts, Tensor packed,
                  Tensor scale) const override {
    if (!supports(gate_up, counts, packed, scale)) {
      throw std::invalid_argument("unsupported Ascend SwigluQuant operands");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::CheckAcl(
        aclrtlaunch_swiglu_quant(
            block_dim_, stream, const_cast<void*>(gate_up.data()),
            const_cast<void*>(packed.data()), const_cast<void*>(scale.data()),
            const_cast<void*>(counts.data()), rows_, cols_,
            count_groups_, dtype_code_),
        "SwigluQuant custom kernel launch");
  }

 private:
  int64_t rows_{0};
  int64_t cols_{0};
  int64_t count_groups_{0};
  int64_t dtype_code_{0};
  uint32_t block_dim_{1};
};

}  // namespace infini::ops

#endif
