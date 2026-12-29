#ifndef INFINI_OPS_ASCEND_ROPE_COS_SIN_GATHER_KERNEL_H_
#define INFINI_OPS_ASCEND_ROPE_COS_SIN_GATHER_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_index_select.h"
#include "base/rope_cos_sin_gather.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

namespace rope_gather_detail {

struct Tables {
  void* cosine{nullptr};
  void* sine{nullptr};
};

inline size_t ElementSize(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ? 2 : 0;
}

inline std::shared_ptr<Tables> GetOrCreateTables(const Tensor& cache,
                                                 int64_t head_dim) {
  const auto elem = ElementSize(cache.dtype());
  if (elem == 0) {
    throw std::invalid_argument(
        "RopeCosSinGather requires float16/bfloat16 cache");
  }
  const int64_t max_seq = static_cast<int64_t>(cache.size(0));
  const int64_t packed_dim = static_cast<int64_t>(cache.size(1));
  if (packed_dim != head_dim || head_dim % 2 != 0) {
    throw std::invalid_argument(
        "RopeCosSinGather expects packed [cos|sin] cache with rotary_dim == head_dim");
  }
  using Key = std::tuple<uintptr_t, int64_t, int64_t, int>;
  thread_local std::map<Key, std::weak_ptr<Tables>> cache_map;
  const Key key{reinterpret_cast<uintptr_t>(cache.data()), max_seq, head_dim,
                static_cast<int>(cache.dtype())};
  if (auto found = cache_map[key].lock()) return found;

  auto tables = std::make_shared<Tables>();
  const auto table_bytes =
      static_cast<size_t>(max_seq * head_dim) * elem;
  ascend::CheckAcl(aclrtMalloc(&tables->cosine, table_bytes,
                               ACL_MEM_MALLOC_NORMAL_ONLY),
                   "RopeCosSinGather cosine table allocation");
  ascend::CheckAcl(aclrtMalloc(&tables->sine, table_bytes,
                               ACL_MEM_MALLOC_NORMAL_ONLY),
                   "RopeCosSinGather sine table allocation");

  const auto packed_bytes =
      static_cast<size_t>(max_seq * packed_dim) * elem;
  std::vector<uint8_t> packed(packed_bytes);
  ascend::CheckAcl(aclrtMemcpy(packed.data(), packed_bytes, cache.data(),
                               packed_bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                   "RopeCosSinGather cache download");
  std::vector<uint8_t> cosine(table_bytes);
  std::vector<uint8_t> sine(table_bytes);
  const int64_t half = head_dim / 2;
  for (int64_t pos = 0; pos < max_seq; ++pos) {
    const uint8_t* row = packed.data() + pos * packed_dim * elem;
    for (int64_t i = 0; i < head_dim; ++i) {
      const int64_t src = i % half;
      std::memcpy(cosine.data() + (pos * head_dim + i) * elem,
                  row + src * elem, elem);
      std::memcpy(sine.data() + (pos * head_dim + i) * elem,
                  row + (half + src) * elem, elem);
    }
  }
  ascend::CheckAcl(aclrtMemcpy(tables->cosine, table_bytes, cosine.data(),
                               table_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                   "RopeCosSinGather cosine upload");
  ascend::CheckAcl(aclrtMemcpy(tables->sine, table_bytes, sine.data(),
                               table_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                   "RopeCosSinGather sine upload");
  cache_map[key] = tables;
  return tables;
}

}  // namespace rope_gather_detail

template <>
class Operator<RopeCosSinGather, Device::Type::kAscend, 0>
    : public RopeCosSinGather {
 public:
  static bool supports(Tensor cos_out, Tensor sin_out,
                       const Tensor cos_sin_cache,
                       const Tensor positions) {
    if (cos_out.device().type() != Device::Type::kAscend ||
        (cos_out.dtype() != DataType::kFloat16 &&
         cos_out.dtype() != DataType::kBFloat16) ||
        cos_out.ndim() != 2 || !cos_out.IsContiguous() ||
        sin_out.device() != cos_out.device() ||
        sin_out.dtype() != cos_out.dtype() || sin_out.ndim() != 2 ||
        sin_out.shape() != cos_out.shape() || !sin_out.IsContiguous() ||
        cos_sin_cache.device() != cos_out.device() ||
        cos_sin_cache.dtype() != cos_out.dtype() ||
        cos_sin_cache.ndim() != 2 || !cos_sin_cache.IsContiguous() ||
        positions.device() != cos_out.device() ||
        (positions.dtype() != DataType::kInt32 &&
         positions.dtype() != DataType::kInt64) ||
        positions.ndim() != 1 || !positions.IsContiguous()) {
      return false;
    }
    const auto tokens = cos_out.size(0);
    const auto dim = cos_out.size(1);
    return tokens > 0 && dim > 0 && dim % 2 == 0 &&
           positions.size(0) == tokens &&
           cos_sin_cache.size(1) == dim && cos_sin_cache.size(0) > 0;
  }

  Operator(Tensor cos_out, Tensor sin_out, const Tensor cos_sin_cache,
           const Tensor positions)
      : RopeCosSinGather(cos_out, sin_out, cos_sin_cache, positions),
        cos_out_cache_(cos_out),
        sin_out_cache_(sin_out),
        positions_cache_(positions),
        head_dim_(static_cast<int64_t>(cos_out.size(1))) {
    if (!supports(cos_out, sin_out, cos_sin_cache, positions)) {
      throw std::invalid_argument(
          "unsupported Ascend RopeCosSinGather operands");
    }
    tables_ = rope_gather_detail::GetOrCreateTables(cos_sin_cache, head_dim_);
    const auto dtype = ascend::ToAclDtype(cos_out.dtype());
    table_cos_cache_ = ascend::AclTensorCache(
        {static_cast<int64_t>(cos_sin_cache.size(0)), head_dim_}, dtype,
        tables_->cosine);
    table_sin_cache_ = ascend::AclTensorCache(
        {static_cast<int64_t>(cos_sin_cache.size(0)), head_dim_}, dtype,
        tables_->sine);
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    cos_out_cache_.release();
    sin_out_cache_.release();
    positions_cache_.release();
    table_cos_cache_.release();
    table_sin_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor cos_out, Tensor sin_out,
                  const Tensor cos_sin_cache,
                  const Tensor positions) const override {
    if (!supports(cos_out, sin_out, cos_sin_cache, positions)) {
      throw std::invalid_argument(
          "unsupported Ascend RopeCosSinGather operands at execution");
    }
    auto* t_cos_out = cos_out_cache_.get(cos_out.data());
    auto* t_sin_out = sin_out_cache_.get(sin_out.data());
    auto* t_pos =
        positions_cache_.get(const_cast<void*>(positions.data()));
    auto* t_cos_table = table_cos_cache_.get(tables_->cosine);
    auto* t_sin_table = table_sin_cache_.get(tables_->sine);

    aclOpExecutor* cos_exec = nullptr;
    uint64_t cos_ws = 0;
    ascend::CheckAcl(
        aclnnIndexSelectGetWorkspaceSize(t_cos_table, 0, t_pos, t_cos_out,
                                         &cos_ws, &cos_exec),
        "RopeCosSinGather cosine workspace query");
    aclOpExecutor* sin_exec = nullptr;
    uint64_t sin_ws = 0;
    ascend::CheckAcl(
        aclnnIndexSelectGetWorkspaceSize(t_sin_table, 0, t_pos, t_sin_out,
                                         &sin_ws, &sin_exec),
        "RopeCosSinGather sine workspace query");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, std::max(cos_ws, sin_ws), "rope_cos_sin_gather");
    ascend::CheckAcl(
        aclnnIndexSelect(arena.buf, cos_ws, cos_exec, stream),
        "RopeCosSinGather cosine execution");
    ascend::CheckAcl(
        aclnnIndexSelect(arena.buf, sin_ws, sin_exec, stream),
        "RopeCosSinGather sine execution");
  }

 private:
  mutable ascend::AclTensorCache cos_out_cache_;
  mutable ascend::AclTensorCache sin_out_cache_;
  mutable ascend::AclTensorCache positions_cache_;
  mutable ascend::AclTensorCache table_cos_cache_;
  mutable ascend::AclTensorCache table_sin_cache_;
  std::shared_ptr<rope_gather_detail::Tables> tables_;
  int64_t head_dim_;
};

}  // namespace infini::ops

#endif
