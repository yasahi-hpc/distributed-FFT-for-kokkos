#ifndef KOKKOSFFT_DISTRIBUTED_CUFFT_MP_TRANSFORM_HPP
#define KOKKOSFFT_DISTRIBUTED_CUFFT_MP_TRANSFORM_HPP

#include <Kokkos_Core.hpp>
#include <KokkosFFT.hpp>

namespace KokkosFFT {
namespace Distributed {
namespace Impl {

/// \brief Execute the cuFFTMp plan for distributed FFT: copy (or transpose)
/// the input into the NVSHMEM buffer, transform in place there, and copy (or
/// transpose) the buffer into the output with the normalization (one pass:
/// the plan scales in the transform, ScopedCufftMpPlan::scales_in_transform)
/// \tparam ExecutionSpace Kokkos execution space type
/// \tparam PlanType ScopedCufftMpPlan type
/// \tparam InViewType Kokkos View type for input data
/// \tparam OutViewType Kokkos View type for output data
///
/// \param[in] exec_space Kokkos execution space
/// \param[in] scoped_plan cuFFTMp plan
/// \param[in] in Input data view
/// \param[out] out Output data view
/// \param[in] in_extents Extents of the input data
/// \param[in] out_extents Extents of the output data
/// \param[in] in_map Axis mapping for input data
/// \param[in] out_map Axis mapping for output data
/// \param[in] direction Direction of the FFT (forward/backward)
/// \param[in] coef Normalization coefficient of the output (1: none)
/// \throws std::runtime_error if cufftXtExecDescriptor fails
template <typename ExecutionSpace, typename PlanType, typename InViewType,
          typename OutViewType, typename ScaleType>
inline void exec_plan(
    const ExecutionSpace& exec_space, const PlanType& scoped_plan,
    const InViewType& in, const OutViewType& out,
    const std::array<std::size_t, InViewType::rank()>& in_extents,
    const std::array<std::size_t, OutViewType::rank()>& out_extents,
    const KokkosFFT::axis_type<InViewType::rank()>& in_map,
    const KokkosFFT::axis_type<OutViewType::rank()>& out_map,
    KokkosFFT::Direction direction, ScaleType coef) {
  using in_value_type  = typename InViewType::non_const_value_type;
  using out_value_type = typename OutViewType::non_const_value_type;
  using in_data_type =
      KokkosFFT::Impl::add_pointer_n_t<in_value_type, InViewType::rank()>;
  using out_data_type =
      KokkosFFT::Impl::add_pointer_n_t<out_value_type, OutViewType::rank()>;
  using execution_space_type = typename InViewType::execution_space;

  using InRightViewType =
      Kokkos::View<in_data_type, Kokkos::LayoutRight, execution_space_type>;
  using OutRightViewType =
      Kokkos::View<out_data_type, Kokkos::LayoutRight, execution_space_type>;

  auto in_buffer =
      scoped_plan.template buffer_data<InRightViewType>(in_extents);
  auto out_buffer =
      scoped_plan.template buffer_data<OutRightViewType>(out_extents);

  KokkosFFT::Impl::transpose<true>(exec_space, in, in_buffer, in_map);
  {
    auto* idata = reinterpret_cast<typename KokkosFFT::Impl::fft_data_type<
        ExecutionSpace, in_value_type>::type*>(in_buffer.data());
    auto* odata = reinterpret_cast<typename KokkosFFT::Impl::fft_data_type<
        ExecutionSpace, out_value_type>::type*>(out_buffer.data());
    KokkosFFT::Impl::exec_plan(scoped_plan.plan(direction), idata, odata,
                               direction);
  }
  if (coef == ScaleType(1)) {
    KokkosFFT::Impl::transpose<true>(exec_space, out_buffer, out, out_map);
  } else {
    KokkosFFT::Impl::transpose<true, true>(exec_space, out_buffer, out, out_map,
                                           coef);
  }
}

}  // namespace Impl
}  // namespace Distributed
}  // namespace KokkosFFT

#endif
