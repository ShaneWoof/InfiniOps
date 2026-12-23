#pragma once
#include <algorithm>
#include <stdexcept>

#include "aclrtlaunch_qk_decode.h"
#include "base/qk_decode.h"
#include "native/ascend/error_.h"

namespace infini::ops {

template <>
class Operator<QkDecode, Device::Type::kAscend, 0> : public QkDecode {
 public:
  Operator(const Tensor packed, const Tensor q_weight, const Tensor k_weight,
           const Tensor positions, const Tensor table, const Tensor slot_mapping,
           const Tensor key_cache, const Tensor value_cache, float eps,
           Tensor q, Tensor k, Tensor v)
      : QkDecode(packed, q_weight, k_weight, positions, table, slot_mapping,
                 key_cache, value_cache, eps, q, k, v) {
    const auto n = positions.numel();
    if (n == 0 || n > 16 || positions.dtype() != DataType::kInt64 ||
        positions.device() != packed.device() || !positions.IsContiguous() ||
        packed.shape() != Tensor::Shape{n, 1280} || q_weight.numel() != 128 ||
        k_weight.numel() != 128 || table.ndim() != 2 || table.size(1) != 128 ||
        q.shape() != Tensor::Shape{n, 8, 128} ||
        k.shape() != Tensor::Shape{n, 1, 128} || v.shape() != k.shape() ||
        slot_mapping.ndim() != 1 || slot_mapping.dtype() != DataType::kInt64 ||
        slot_mapping.numel() != n || slot_mapping.device() != packed.device() ||
        !slot_mapping.IsContiguous() || key_cache.ndim() != 4 ||
        value_cache.shape() != key_cache.shape() || key_cache.size(2) != 1 ||
        key_cache.size(3) != 128 || key_cache.device() != packed.device() ||
        value_cache.device() != packed.device() || !(eps > 0)) {
      throw std::invalid_argument("invalid Ascend QkDecode layout");
    }
    for (auto tensor : {packed, q_weight, k_weight, table, q, k, v,
                        key_cache, value_cache}) {
      if (tensor.dtype() != DataType::kBFloat16 || !tensor.IsContiguous() ||
          tensor.device() != packed.device())
        throw std::invalid_argument("QkDecode expects contiguous BF16 tensors");
    }
  }
  bool capture_safe() const override { return true; }
  void operator()(const Tensor packed, const Tensor q_weight,
                  const Tensor k_weight, const Tensor positions,
                  const Tensor table, const Tensor slot_mapping,
                  const Tensor key_cache, const Tensor value_cache, float eps,
                  Tensor q, Tensor k, Tensor v) const override {
    auto ptr = [](Tensor t) { return const_cast<void*>(t.data()); };
    const int n = static_cast<int>(positions.numel());
    ascend::CheckAcl(
        aclrtlaunch_qk_decode(std::min(40, 10 * n),
                              static_cast<aclrtStream>(stream_), ptr(packed),
                              ptr(q_weight), ptr(k_weight), ptr(positions),
                              ptr(table), ptr(q), ptr(k), ptr(v),
                              ptr(slot_mapping), ptr(key_cache),
                              ptr(value_cache), n, eps),
        "QkDecode");
  }
};
}  // namespace infini::ops
