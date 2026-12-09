#include "../test.hpp"
#include <cmath>
#include <limits>

template<typename Type>
void test_logdet_finite();

template<typename Type>
void test_logdet_nonfinite();

// =============================================================================
// Test Cases
// =============================================================================

COMPLEX_NSL_TEST_CASE( "LinAlg: logdet of finite diagonal matrices", "[LinAlg,logdet]" ) {
    test_logdet_finite<TestType>();
}

COMPLEX_NSL_TEST_CASE( "LinAlg: logdet of a non-finite matrix is NaN", "[LinAlg,logdet,nonfinite]" ) {
    test_logdet_nonfinite<TestType>();
}

//=======================================================================
// Implementation Details
//=======================================================================

template<typename Type>
void test_logdet_finite(){
    using Real = NSL::RealTypeOf<Type>;
    const Real tol = std::is_same_v<Real, float> ? 1e-5 : 1e-12;
    const Real pi = 3.14159265358979;

    // diag(2, 3, 4): log 24, no phase
    NSL::Tensor<Type> D = NSL::Matrix::Identity<Type>(3);
    D(0,0) = Type(2); D(1,1) = Type(3); D(2,2) = Type(4);
    const Type ld = NSL::LinAlg::logdet(D);
    REQUIRE( std::abs(ld.real() - std::log(Real(24))) < tol );
    REQUIRE( std::abs(ld.imag()) < tol );

    // diag(2, -3, 1): log 6 with phase pi (a negative determinant)
    D(1,1) = Type(-3); D(2,2) = Type(1);
    const Type ldn = NSL::LinAlg::logdet(D);
    REQUIRE( std::abs(ldn.real() - std::log(Real(6))) < tol );
    REQUIRE( std::abs(std::abs(ldn.imag()) - pi) < tol );

    // logdet(1 + F) with F = diag(1, 2, 3): log 24
    NSL::Tensor<Type> F = NSL::Matrix::Identity<Type>(3);
    F(1,1) = Type(2); F(2,2) = Type(3);
    const Type ld1 = NSL::LinAlg::logdet1plusF(F);
    REQUIRE( std::abs(ld1.real() - std::log(Real(24))) < tol );
    REQUIRE( std::abs(ld1.imag()) < tol );
}

template<typename Type>
void test_logdet_nonfinite(){
    // A NaN or an infinite entry (e.g. e^phi overflowing in a wild HMC trajectory) must give a NaN log determinant,
    // without the LAPACK call: MKL's ZGEBAL (inside linalg_eigvals) aborts on NaN and the process crashes.
    using Real = NSL::RealTypeOf<Type>;
    for (const Real bad : {std::numeric_limits<Real>::quiet_NaN(), std::numeric_limits<Real>::infinity()}) {
        NSL::Tensor<Type> A = NSL::Matrix::Identity<Type>(4);
        A(1,2) = Type(bad);
        REQUIRE( std::isnan(NSL::LinAlg::logdet(A).real()) );
        REQUIRE( std::isnan(NSL::LinAlg::logdet1plusF(A).real()) );
    }
}
