#pragma once

#include <cub/util_namespace.cuh>

#include <cuda/__type_traits/is_specialization_of.h>

CUB_NAMESPACE_BEGIN

namespace cub::detail
{
template <typename MinOpT, typename MaxOpT>
struct MinMaxOp
{
  MinOpT min_op;
  MaxOpT max_op;
};

template <typename T>
inline constexpr bool is_min_max_op_v = ::cuda::__is_specialization_of_v<T, MinMaxOp>;
} // namespace cub::detail

CUB_NAMESPACE_END
