#ifndef NSL_BRIDGE_LINK_TPP
#define NSL_BRIDGE_LINK_TPP

/*! \file bridgeLink.tpp
 *  \brief Bridge link for charge-basis HMC: finite variance of observables quadratic in the propagator.
 *
 *  Why: the weight w(phi) = e^{-S_g} |det M_p(phi)|^2 vanishes quadratically at zeros of det M_p, where the
 *  propagator grows like 1/det. Estimators linear in M_p^{-1} keep a finite variance, but estimators quadratic
 *  in it (equal-time spin/charge correlations, every two-body correlator) have an infinite variance (Shi and
 *  Zhang, Phys. Rev. E 93, 033303 (2016)). The bridge link removes the zeros from the sampled weight and
 *  restores the target by reweighting.
 *
 *  Construction (finite temperature, charge basis; a sum of sign-free terms as in the "exact bridge link" of
 *  Wan and Zhang, Phys. Rev. E 112, 065309 (2025)): the bridge operator at time slice b is
 *      Lambda = 1/(2 Nx) sum_{i, x = +-1} e^{i theta x q_i},   q_i = n_{i up} + n_{i down} - 1,
 *  i.e. the fermion weight at the field shifted by c_{i,x} = theta x e_{b,i}. The chain samples the pair
 *  (phi, k = (i, x)) with weight e^{-S_g(phi)} |det M_p(phi + c_k)|^2:
 *   - HMC (and radial) updates of phi at fixed k: HubbardFermionAction::setShift(c_k);
 *   - a heat-bath update of k at fixed phi before every HMC trajectory (this class):
 *         P(k | phi) = R_k / sum_k' R_k',   R_k = |det M_p(phi + c_k)|^2 / |det M_p(phi)|^2
 *                                                 = |1 + (e^{i theta x} - 1) n_i(b)|^2.
 *     n_x(t) = -i d log det M_p / d phi_{t,x} is the generalized density <c^+_x c_x> of the configuration:
 *     det M_p is affine in e^{i phi_{t,x}}, so shifting phi_{t,x} by Delta multiplies det M_p by
 *     1 + (e^{i Delta} - 1) n_x(t) exactly. With Re n = 1/2 (below), n = 1/2 + i y with y = 1/2 dS_F/dphi
 *     (the fermion action -log|det M_p|^2 at the unshifted field), so the ratios follow from the force:
 *         R_{i,+-} = (cos(theta/2) -+ 2 y_i(b) sin(theta/2))^2.
 *  The marginal of phi is e^{-S_g} |det M_p(phi)|^2 Lambda(phi), Lambda(phi) = mean_k R_k(phi); the stored
 *  configurations are phi (unshifted), so measurements are taken as usual and
 *      <O> = < O / Lambda > / < 1 / Lambda >.
 *  Lambda is computed in the analysis from the measured equal-time propagator at slice b (n = 1 - G(b,b)).
 *
 *  Multi-slice bridge (slice = AllSlices): the same operator averaged over all time slices, k = (t, i, x),
 *  2 Nx Nt terms, c_k = theta x e_{t,i}, and Lambda = mean_{t,i,x} R_{t,i,x}. The ratios at every slice come from
 *  the same force, so the heat bath costs the same. At theta = pi/2, Lambda = mean_{t,i} (1/2 + 2 y_i(t)^2) is the
 *  configuration's estimator of the local moment <s_x^2>.
 *  Why one slice is not enough: near a zero of det M_p, at distance s along the unit normal g of the zero set in
 *  field space (sum_{t,i} g_{t,i}^2 = 1), y_i(t) ~ -g_{t,i} / s, so
 *      single slice:  Lambda_b   ~ cos^2(theta/2) + (4 sin^2(theta/2) / Nx)      |g_b|^2 / s^2,
 *      all slices:    Lambda_all ~ cos^2(theta/2) + (4 sin^2(theta/2) / (Nx Nt))       1 / s^2.
 *  The single-slice bridge sees a zero only through |g_b|^2, the share of the normal at slice b. Near-zero modes are
 *  localized in imaginary time, so for a zero away from b that share is exponentially small: Lambda_b stays at its
 *  floor until s is tiny, the chain samples the plain weight ~ s^2 there, and O / Lambda_b, with O ~ C_O / s^2, can
 *  reach C_O / |g_b|^2. The bound is not uniform over the zeros, and the heavy tails come back as beta grows in units
 *  of the width of a mode. Example (perylene, Mataga-Nishimoto, beta = 24, Nt = 288, b = 0): near one zero the
 *  per-slice Lambda_t peaked at 1.1e5 at tau ~ 8 while Lambda_0 stayed at 0.6, the chain stuck, and the numerator
 *  <s^2>_phi / Lambda_0 reached 1303 against ~1 on a typical configuration. The multi-slice Lambda grows like
 *  1/(Nx Nt s^2) at every zero, wherever its normal points.
 *
 *  Why the variance is finite (mu = 0, bipartite lattice): on every configuration Re n_x(t) = 1/2, so with
 *  n = 1/2 + i y,  R_{i,+-} = (cos(theta/2) -+ 2 y_i sin(theta/2))^2  and
 *      Lambda = cos^2(theta/2) + (4 sin^2(theta/2) / Nx) sum_i y_i(b)^2  >=  cos^2(theta/2)
 *  (multi-slice: the mean over t of the same). So 1/Lambda <= 1/cos^2(theta/2) is bounded, and near a zero of
 *  det M_p, where y ~ 1/det, Lambda grows like 1/det^2: O/Lambda stays bounded for O up to quadratic in the
 *  propagator. theta in (0, pi); pi/2 by default.
 *
 *  Complex action (mu != 0, an imaginary mu, or an offset: setComplexAction(true)): both spins see the same field
 *  and mu, so det M_h = (a phase) e^{-eps Nt Nx} det M_p for every field (eps = delta mu - offset), and the sampled
 *  weight |det M_p det M_h| e^{-Re S_g} is again |det M_p|^2 e^{-Re S_g} up to a constant. The ratios keep their
 *  form, R_{i,x} = |1 + (e^{i theta x} - 1) n_i|^2, but n is now a general complex number: with S_F = -log det M_p
 *  - log det M_h = -2 log det M_p + i sum phi + const, dS_F/dphi_{t,x} = i (1 - 2 n_x(t)), so
 *      n = (1 + i dS_F/dphi) / 2   (complex derivative of the complex action at the field phi + i offset).
 *  The bound needs no Re n = 1/2: for any complex n, (R_{i,+} + R_{i,-}) / 2 = 1 + 2 Re(a) Re(n) + |a|^2 |n|^2
 *  with a = e^{i theta} - 1 is at least 1 - Re(a)^2 / |a|^2 = cos^2(theta/2). So 1/Lambda <= 1/cos^2(theta/2)
 *  holds as at mu = 0. The analysis reweights by 1/Lambda and by the phase e^{-i Im S} of the unshifted field.
 *
 *  Requirements: charge basis (HubbardExp), bipartite lattice. Without setComplexAction(true) also mu = 0 and a
 *  real field (offset 0), where the ratios use Re n = 1/2 as above. Element access is on the CPU.
 */

#include "Tensor/Factory/like.tpp"
#include "complex.hpp"
#include "concepts.hpp"
#include "logger.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace NSL::MCMC {

template<NSL::Concept::isNumber Type, typename FermionActionType>
class BridgeLink {
    public:

    //! the value of `slice` that selects the multi-slice bridge (all time slices)
    static constexpr NSL::size_t AllSlices = std::numeric_limits<NSL::size_t>::max();

    //! \p fermionAction: the fermion action whose copies sample the chain; this class keeps its own copy for
    //! the heat bath and installs the shared shift in \p fermionAction (do this before the action is copied
    //! into an NSL::Action::Action or an integrator). \p slice: the time slice b, or AllSlices for the
    //! multi-slice bridge; \p theta: the phase.
    BridgeLink(FermionActionType & fermionAction, NSL::size_t Nt, NSL::size_t Nx, double theta, NSL::size_t slice,
               NSL::Device device = NSL::Device("CPU")) :
        theta_(theta), slice_(slice), Nt_(Nt), Nx_(Nx),
        shift_(std::make_shared<NSL::Tensor<Type>>(device, Nt, Nx)),
        r_(1)
    {
        if (!(theta > 0 && theta < M_PI)) {
            throw std::invalid_argument(fmt::format("BridgeLink: theta must lie in (0, pi), got {}", theta));
        }
        if (slice >= Nt && slice != AllSlices) {
            throw std::invalid_argument(fmt::format("BridgeLink: slice {} outside 0..{}", slice, Nt - 1));
        }
        (*shift_) = Type(0);
        fermionAction.setShift(shift_);
        action_ = std::make_shared<FermionActionType>(fermionAction);
        action_->setShift(nullptr);                        // the heat bath needs the unshifted field
    }

    //! the number of bridge terms: 2 Nx (one slice) or 2 Nx Nt (all slices)
    NSL::size_t terms() const { return 2 * Nx_ * (allSlices() ? Nt_ : 1); }
    //! the time slice, site and sign x = +-1 of term k (k = 2 (t Nx + i) + (x < 0); t = slice() for one slice)
    NSL::size_t termSlice(NSL::size_t k) const { return allSlices() ? (k / 2) / Nx_ : slice_; }
    NSL::size_t termSite(NSL::size_t k) const { return (k / 2) % Nx_; }
    double termSign(NSL::size_t k) const { return (k % 2) ? -1. : 1.; }

    //! for a complex action (mu != 0, an imaginary mu or an offset): the ratios from the complex n (see the file
    //! documentation). Without it, the ratios use Re n = 1/2 (mu = 0, real field), as before.
    void setComplexAction(bool on) { complexAction_ = on; }
    bool complexAction() const { return complexAction_; }

    //! bridge ratios R_k = |det M_p(phi + c_k)|^2 / |det M_p(phi)|^2 of every term k at the configuration phi
    std::vector<double> ratios(const NSL::Tensor<Type> & phi) {
        const torch::Tensor dS = action_->grad(phi).begin()->second;
        if (complexAction_) { return complexRatios_(dS); }
        // y = 1/2 dS_F/dphi = Im n at every (t, x), as a contiguous double array on the CPU
        const torch::Tensor y = (0.5 * torch::real(dS)).to(torch::kCPU, torch::kDouble).contiguous();
        const double * yp = y.data_ptr<double>();
        const double c = std::cos(theta_ / 2), s = std::sin(theta_ / 2);
        const NSL::size_t t0 = allSlices() ? 0 : slice_, nt = allSlices() ? Nt_ : 1;
        std::vector<double> R(2 * Nx_ * nt);
        for (NSL::size_t t = 0; t < nt; ++t) {
            for (NSL::size_t i = 0; i < Nx_; ++i) {
                const double yi = yp[(t0 + t) * Nx_ + i];
                R[2 * (t * Nx_ + i)]     = (c - 2 * yi * s) * (c - 2 * yi * s);   // x = +1
                R[2 * (t * Nx_ + i) + 1] = (c + 2 * yi * s) * (c + 2 * yi * s);   // x = -1
            }
        }
        return R;
    }

    //! Lambda(phi) = mean_k R_k: the reweighting factor of the configuration is 1/Lambda
    double lambda(const NSL::Tensor<Type> & phi) {
        const std::vector<double> R = ratios(phi);
        double sum = 0;
        for (double r : R) sum += r;
        return sum / R.size();
    }

    //! heat-bath update of k at fixed phi; sets the shared shift. Returns true (the action changed).
    template<typename ConfigurationType>
    bool operator()(ConfigurationType & config) {
        const std::vector<double> R = ratios(config["phi"]);
        double total = 0;
        for (double r : R) total += r;
        if (!std::isfinite(total) || total <= 0) {
            throw std::runtime_error(fmt::format("BridgeLink: invalid bridge weights (sum {})", total));
        }
        const double u = r_.rand()[0] * total;
        NSL::size_t k = 0;
        for (double acc = R[0]; acc < u && k + 1 < R.size(); acc += R[++k]) {}
        st_->k = k;
        st_->lambda = total / R.size();
        (*shift_) = Type(0);
        // index_put_ instead of element access: the shift may live on the GPU
        torch::Tensor(*shift_).index_put_({int64_t(termSlice(k)), int64_t(termSite(k))}, Type(theta_ * termSign(k)));
        return true;
    }

    //! the current term k and Lambda of the configuration of the last heat bath
    NSL::size_t term() const { return st_->k; }
    double lastLambda() const { return st_->lambda; }
    double theta() const { return theta_; }
    //! the bridge slice b, or AllSlices
    NSL::size_t slice() const { return slice_; }
    bool allSlices() const { return slice_ == AllSlices; }

    private:
    //! R_{t,i,+-} = |1 + (e^{+-i theta} - 1) n_i(t)|^2 with n = (1 + i dS_F/dphi) / 2 (complex action)
    std::vector<double> complexRatios_(const torch::Tensor & dS) const {
        const torch::Tensor d = dS.to(torch::kCPU, torch::kComplexDouble).contiguous();
        const c10::complex<double> * dp = d.data_ptr<c10::complex<double>>();
        const std::complex<double> ap(std::cos(theta_) - 1, std::sin(theta_)), am(std::cos(theta_) - 1, -std::sin(theta_));
        const std::complex<double> I(0, 1);
        const NSL::size_t t0 = allSlices() ? 0 : slice_, nt = allSlices() ? Nt_ : 1;
        std::vector<double> R(2 * Nx_ * nt);
        for (NSL::size_t t = 0; t < nt; ++t) {
            for (NSL::size_t i = 0; i < Nx_; ++i) {
                const c10::complex<double> g = dp[(t0 + t) * Nx_ + i];
                const std::complex<double> n = 0.5 * (1.0 + I * std::complex<double>(g.real(), g.imag()));
                R[2 * (t * Nx_ + i)]     = std::norm(1.0 + ap * n);   // x = +1
                R[2 * (t * Nx_ + i) + 1] = std::norm(1.0 + am * n);   // x = -1
            }
        }
        return R;
    }

    double theta_;
    bool complexAction_ = false;
    NSL::size_t slice_;
    NSL::size_t Nt_;
    NSL::size_t Nx_;
    std::shared_ptr<NSL::Tensor<Type>> shift_;
    std::shared_ptr<FermionActionType> action_;
    NSL::Tensor<double> r_;
    struct State { NSL::size_t k = 0; double lambda = 1; };
    std::shared_ptr<State> st_ = std::make_shared<State>();    // shared by the copies (RadialHMC keeps one)
};

} // namespace NSL::MCMC

#endif // NSL_BRIDGE_LINK_TPP
