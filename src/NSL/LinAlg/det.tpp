#ifndef NSL_LINALG_DET_TPP
#define NSL_LINALG_DET_TPP

#include <limits>
#include "../Tensor.hpp"

namespace NSL::LinAlg {

template <typename Type> 
Type det(const NSL::Tensor<Type> & t){
    //! \todo: if t is not a matrix we would have a stack of determinants: Handle this case.
    //! \todo: add det as a Tensor member
    return torch::det( t ).template item<Type>(); 
}

template <typename Type> 
Type logdet(const NSL::Tensor<Type> & t){
    if (!torch::isfinite(t).all().template item<bool>()) {
        // A non-finite matrix (e.g. e^phi overflowing in a wild HMC trajectory in the spin basis): no LAPACK call,
        // since MKL's ZGEBAL (inside linalg_eigvals) aborts on NaN and the process then crashes. The NaN action makes
        // the HMC reject the proposal (non-finite dH).
        return Type(std::numeric_limits<NSL::RealTypeOf<Type>>::quiet_NaN());
    }

    NSL::Tensor<Type> ev = torch::linalg_eigvals(t); // eigenvalues of the sausage (slowest part of the calculation, but what can we do?)
    NSL::Tensor<Type> logev=torch::log(ev);    // logarithm of eigenvalues

    Type logevsum = logev.sum(); // sum the elements, which gives logdet
    logevsum = Type (logevsum.real(), std::remainder(logevsum.imag(), 6.28318530717959)); // mod the imaginary part into -2pi,2pi

    return logevsum;  
}

template <typename Type> 
Type logdet1plusF(const NSL::Tensor<Type> & t){
    if (!torch::isfinite(t).all().template item<bool>()) {
        // A non-finite matrix (e.g. e^phi overflowing in a wild HMC trajectory in the spin basis): no LAPACK call,
        // since MKL's ZGEBAL (inside linalg_eigvals) aborts on NaN and the process then crashes. The NaN action makes
        // the HMC reject the proposal (non-finite dH).
        return Type(std::numeric_limits<NSL::RealTypeOf<Type>>::quiet_NaN());
    }

    NSL::Tensor<Type> ev = torch::linalg_eigvals(t);   // eigenvalues of the sausage (slowest part of the calculation, but what can we do?)
    NSL::Tensor<Type> log1plusF=torch::log(1.0+ev);    // logarithm of 1+eigenvalues

    Type logdet1pF = log1plusF.sum(); // sum the elements, which gives logdet
    logdet1pF = Type (logdet1pF.real(), std::remainder(logdet1pF.imag(), 6.28318530717959)); // mod the imaginary part into -2pi,2pi

    return logdet1pF;  
}

} // namespace NSL::LinAlg

#endif // NSL_LINALG_DET_TPP
