#include "../test.hpp"

// NSL::MCMC::BridgeLink (src/NSL/MarkovChain/bridgeLink.tpp) on a 4-site ring (bipartite, mu = 0):
//  - the bridge ratios R_k from the force equal the determinant ratios exp(-(S_F(phi + c_k) - S_F(phi)));
//  - Lambda = mean_k R_k >= cos^2(theta/2);
//  - the heat bath installs the shift in every copy of the fermion action (also inside NSL::Action::Action);
//  - the heat bath draws k with probability R_k / sum R.

TEST_CASE("BridgeLink: ratios, bound, shared shift and heat bath", "[MarkovChain,bridge]") {
    typedef NSL::complex<double> Type;
    const NSL::size_t Nt = 8, Nx = 4;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["beta"] = Type(2.);
    params["U"] = Type(4.);
    params["mu"] = 0.;
    params["Nt"] = Nt;

    using FermionAction = NSL::Action::HubbardFermionAction<Type, decltype(lattice),
                                                             NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    NSL::Action::HubbardGaugeAction<Type> S_gauge(params);
    FermionAction S_fermion(lattice, params);
    FermionAction unshifted(lattice, params);

    const double theta = M_PI / 2;
    const NSL::size_t slice = 3;
    NSL::MCMC::BridgeLink<Type, FermionAction> bridge(S_fermion, Nt, Nx, theta, slice);
    NSL::Action::Action S = S_gauge + S_fermion;                 // a copy that shares the shift

    auto shifted = [&](const NSL::Tensor<Type> & phi, NSL::size_t k) {
        NSL::Tensor<Type> p(phi, true);
        p(slice, k / 2) += Type(theta * ((k % 2) ? -1. : 1.));
        return p;
    };

    for (int sample = 0; sample < 4; ++sample) {
        NSL::Tensor<Type> phi(Nt, Nx);
        phi.randn();
        phi.imag() = 0;
        phi *= std::sqrt(2. / Nt * 4.);                           // the scale sqrt(delta U) of the gauge action

        const std::vector<double> R = bridge.ratios(phi);
        const double S0 = NSL::real(unshifted.eval(phi));
        double mean = 0;
        for (NSL::size_t k = 0; k < R.size(); ++k) {
            const double ratio = std::exp(-(NSL::real(unshifted.eval(shifted(phi, k))) - S0));
            INFO("sample " << sample << ", k = " << k << ": R = " << R[k] << ", determinant ratio = " << ratio);
            REQUIRE(std::abs(R[k] - ratio) <= 1e-8 * ratio);
            mean += R[k] / R.size();
        }
        REQUIRE(mean >= std::cos(theta / 2) * std::cos(theta / 2) * (1 - 1e-12));

        NSL::Configuration<Type> config{{"phi", phi}};
        REQUIRE(bridge(config));
        const NSL::size_t k = bridge.term();
        const double Sk = NSL::real(unshifted.eval(shifted(phi, k)));
        REQUIRE(std::abs(NSL::real(S_fermion.eval(phi)) - Sk) <= 1e-10 * std::abs(Sk));
        REQUIRE(std::abs(NSL::real(S(config)) - (NSL::real(S_gauge.eval(phi)) + Sk)) <= 1e-10 * std::abs(Sk));
        REQUIRE(std::abs(bridge.lastLambda() - mean) <= 1e-12 * mean);
    }

    // heat-bath frequencies at one configuration
    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= std::sqrt(2. / Nt * 4.);
    const std::vector<double> R = bridge.ratios(phi);
    double total = 0;
    for (double r : R) total += r;
    const int draws = 4000;
    std::vector<int> count(R.size(), 0);
    NSL::Configuration<Type> config{{"phi", phi}};
    for (int d = 0; d < draws; ++d) {
        bridge(config);
        ++count[bridge.term()];
    }
    for (NSL::size_t k = 0; k < R.size(); ++k) {
        const double p = R[k] / total, sigma = std::sqrt(draws * p * (1 - p));
        INFO("k = " << k << ": " << count[k] << " draws, expected " << draws * p);
        REQUIRE(std::abs(count[k] - draws * p) <= 5 * sigma + 1);
    }
}

// The multi-slice bridge (slice = BridgeLink::AllSlices): terms k = 2 (t Nx + i) + (x < 0) at every time slice.
//  - R_k from the force equals the determinant ratio at the field shifted at (t, i), for every k;
//  - the single-slice ratios are the slice-b block of the multi-slice ones;
//  - Lambda >= cos^2(theta/2); the heat bath shifts (t, i) in every copy and draws k with probability R_k / sum R.
TEST_CASE("BridgeLink: all time slices", "[MarkovChain,bridge]") {
    typedef NSL::complex<double> Type;
    const NSL::size_t Nt = 8, Nx = 4;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["beta"] = Type(2.);
    params["U"] = Type(4.);
    params["mu"] = 0.;
    params["Nt"] = Nt;

    using FermionAction = NSL::Action::HubbardFermionAction<Type, decltype(lattice),
                                                             NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    using Bridge = NSL::MCMC::BridgeLink<Type, FermionAction>;
    NSL::Action::HubbardGaugeAction<Type> S_gauge(params);
    FermionAction S_fermion(lattice, params);
    FermionAction S_one(lattice, params);
    FermionAction unshifted(lattice, params);

    const double theta = M_PI / 2;
    Bridge bridge(S_fermion, Nt, Nx, theta, Bridge::AllSlices);
    Bridge one(S_one, Nt, Nx, theta, 5);
    NSL::Action::Action S = S_gauge + S_fermion;
    REQUIRE(bridge.allSlices());
    REQUIRE(!one.allSlices());
    REQUIRE(bridge.terms() == 2 * Nx * Nt);
    REQUIRE(one.terms() == 2 * Nx);
    REQUIRE_THROWS(Bridge(S_one, Nt, Nx, theta, Nt));

    auto shifted = [&](const NSL::Tensor<Type> & phi, NSL::size_t k) {
        NSL::Tensor<Type> p(phi, true);
        p(bridge.termSlice(k), bridge.termSite(k)) += Type(theta * bridge.termSign(k));
        return p;
    };
    auto random_phi = [&]() {
        NSL::Tensor<Type> phi(Nt, Nx);
        phi.randn();
        phi.imag() = 0;
        phi *= std::sqrt(2. / Nt * 4.);
        return phi;
    };

    for (int sample = 0; sample < 3; ++sample) {
        const NSL::Tensor<Type> phi = random_phi();
        const std::vector<double> R = bridge.ratios(phi);
        REQUIRE(R.size() == bridge.terms());
        const double S0 = NSL::real(unshifted.eval(phi));
        double mean = 0;
        for (NSL::size_t k = 0; k < R.size(); ++k) {
            const double ratio = std::exp(-(NSL::real(unshifted.eval(shifted(phi, k))) - S0));
            INFO("sample " << sample << ", k = " << k << " (t " << bridge.termSlice(k) << ", i " << bridge.termSite(k)
                 << "): R = " << R[k] << ", determinant ratio = " << ratio);
            REQUIRE(std::abs(R[k] - ratio) <= 1e-8 * ratio);
            mean += R[k] / R.size();
        }
        REQUIRE(mean >= std::cos(theta / 2) * std::cos(theta / 2) * (1 - 1e-12));
        REQUIRE(std::abs(bridge.lambda(phi) - mean) <= 1e-12 * mean);

        const std::vector<double> R1 = one.ratios(phi);
        for (NSL::size_t k = 0; k < R1.size(); ++k) {
            REQUIRE(std::abs(R1[k] - R[2 * 5 * Nx + k]) <= 1e-14 * R1[k]);
        }

        NSL::Configuration<Type> config{{"phi", phi}};
        REQUIRE(bridge(config));
        const NSL::size_t k = bridge.term();
        const double Sk = NSL::real(unshifted.eval(shifted(phi, k)));
        REQUIRE(std::abs(NSL::real(S_fermion.eval(phi)) - Sk) <= 1e-10 * std::abs(Sk));
        REQUIRE(std::abs(NSL::real(S(config)) - (NSL::real(S_gauge.eval(phi)) + Sk)) <= 1e-10 * std::abs(Sk));
        REQUIRE(std::abs(bridge.lastLambda() - mean) <= 1e-12 * mean);
    }

    // heat-bath frequencies over all 2 Nx Nt terms at one configuration
    const NSL::Tensor<Type> phi = random_phi();
    const std::vector<double> R = bridge.ratios(phi);
    double total = 0;
    for (double r : R) total += r;
    const int draws = 20000;
    std::vector<int> count(R.size(), 0);
    NSL::Configuration<Type> config{{"phi", phi}};
    for (int d = 0; d < draws; ++d) {
        bridge(config);
        ++count[bridge.term()];
    }
    for (NSL::size_t k = 0; k < R.size(); ++k) {
        const double p = R[k] / total, sigma = std::sqrt(draws * p * (1 - p));
        INFO("k = " << k << ": " << count[k] << " draws, expected " << draws * p);
        REQUIRE(std::abs(count[k] - draws * p) <= 5 * sigma + 1);
    }
}

// Complex action (mu != 0 and an offset, setComplexAction(true)): the field phi + i alpha is complex and the ratios
// come from the complex density n = (1 + i dS_F/dphi) / 2.
//  - R_k equals the determinant ratio |det M_p(phi + c_k)|^2 / |det M_p(phi)|^2 = exp(-Re(S_F(phi + c_k) - S_F(phi)))
//    (the hole determinant is a phase times a constant times det M_p, so Re S_F changes by the particle part twice);
//  - Lambda >= cos^2(theta/2) without Re n = 1/2; single slice and all slices.
TEST_CASE("BridgeLink: complex action (mu and an offset)", "[MarkovChain,bridge]") {
    typedef NSL::complex<double> Type;
    const NSL::size_t Nt = 8, Nx = 4;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["beta"] = Type(2.);
    params["U"] = Type(4.);
    params["Nt"] = Nt;
    // mu = 0 with an offset: HubbardFermionAction::grad must not take its real-field shortcut (it did before
    // 2026-12-03, and the ratios then used Re n = 1/2)
    const double mu = GENERATE(0.7, 0.0);
    params["mu"] = mu;
    INFO("mu = " << mu);

    using FermionAction = NSL::Action::HubbardFermionAction<Type, decltype(lattice),
                                                             NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    using Bridge = NSL::MCMC::BridgeLink<Type, FermionAction>;
    FermionAction S_all(lattice, params), S_one(lattice, params), unshifted(lattice, params);
    const double theta = M_PI / 2, alpha = 0.06;
    Bridge all(S_all, Nt, Nx, theta, Bridge::AllSlices), one(S_one, Nt, Nx, theta, 2);
    all.setComplexAction(true);
    one.setComplexAction(true);
    REQUIRE(all.complexAction());

    for (int sample = 0; sample < 3; ++sample) {
        NSL::Tensor<Type> phi(Nt, Nx);
        phi.randn();
        phi.imag() = 0;
        phi *= std::sqrt(2. / Nt * 4.);
        phi.imag() = alpha;                                       // the offset: phi + i alpha
        const double S0 = NSL::real(unshifted.eval(phi));
        for (Bridge * b : {&all, &one}) {
            const std::vector<double> R = b->ratios(phi);
            double mean = 0;
            for (NSL::size_t k = 0; k < R.size(); ++k) {
                NSL::Tensor<Type> p(phi, true);
                p(b->termSlice(k), b->termSite(k)) += Type(theta * b->termSign(k));
                const double ratio = std::exp(-(NSL::real(unshifted.eval(p)) - S0));
                INFO("sample " << sample << (b->allSlices() ? ", all slices" : ", slice 2") << ", k = " << k
                     << ": R = " << R[k] << ", determinant ratio = " << ratio);
                REQUIRE(std::abs(R[k] - ratio) <= 1e-8 * ratio);
                mean += R[k] / R.size();
            }
            REQUIRE(mean >= std::cos(theta / 2) * std::cos(theta / 2) * (1 - 1e-12));
        }
    }
}
