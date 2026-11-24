#include <cuda/__type_traits/is_specialization_of.h>

template <typename MinOpT, typename MaxOpT>
struct MinMaxOp
{
  MinOpT MinOp;
  MaxOpT MaxOp;
};

template <typename T>
inline constexpr bool is_min_max_op_v = ::cuda::__is_specialization_of_v<T, MinMaxOp>;
