#include "../test.hpp"

// The constant imaginary offset alpha = delta * mu removes mu from the charge-basis fermion determinants
// (HubbardExp: particles e^{+i phi + delta mu}, holes e^{-i phi - delta mu} on every slice). With the PPP gauge action
// S_g = 1/2 sum_t phi_t^T (delta V)^-1 phi_t this gives, for every real phi,
//     S(phi + i alpha; mu) - S(phi; 0) = i mu sum_t 1^T V^-1 phi_t - (beta mu^2 / 2) 1^T V^-1 1     (mod 2 pi i),
// so the sampled weight e^{-Re S} at that offset is exactly the mu = 0 weight and all of mu sits in the phase.
// Checked for the action value and for the force: NSL's force is -dS/dphi, so it differs by the constant
// -i mu V^-1 1 on every slice (from the gauge action; the fermion action at phi + i alpha is the one at mu = 0).

namespace {

typedef NSL::complex<double> Type;
const NSL::size_t Nt = 8, Nx = 4;
const double beta = 2.0;

// V on the 4-ring: U on site, U / (1 + d) at ring distance d (positive definite)
NSL::Tensor<double> ringV(double U) {
    NSL::Tensor<double> V(Nx, Nx);
    for (NSL::size_t x = 0; x < Nx; ++x) {
        for (NSL::size_t y = 0; y < Nx; ++y) {
            const NSL::size_t d = std::min<NSL::size_t>((x + Nx - y) % Nx, (y + Nx - x) % Nx);
            V(x, y) = U / (1. + double(d));
        }
    }
    return V;
}

NSL::Parameter params(double mu) {
    NSL::Parameter p;
    p["beta"] = Type(beta);
    p["U"] = Type(4.);
    p["mu"] = Type(mu);
    p["Nt"] = Nt;
    p["Nx"] = Nx;
    return p;
}

} // namespace

TEST_CASE("PPP at mu != 0: the offset delta*mu moves mu into the phase", "[PPP,mu,offset]") {
    using Lattice = NSL::Lattice::Ring<Type>;
    using FermionAction = NSL::Action::HubbardFermionAction<Type, Lattice, NSL::FermionMatrix::HubbardExp<Type, Lattice>>;
    Lattice lattice(Nx);
    const NSL::Tensor<double> V = ringV(4.);
    const torch::Tensor Vinv = torch::linalg_inv(torch::Tensor(V).to(torch::kDouble));
    const torch::Tensor Vinv1 = Vinv.sum(1);                                 // V^-1 1
    const double oneVinvOne = Vinv1.sum().item<double>();                   // 1^T V^-1 1
    const double delta = beta / double(Nt);

    NSL::Parameter p0 = params(0.);
    NSL::Action::PPPGaugeAction<Type> Sg0(V, p0);
    FermionAction Sf0(lattice, p0);
    NSL::Action::Action S0 = Sg0 + Sf0;

    torch::manual_seed(3);
    double worstS = 0, worstF = 0, worstOff = 0;
    for (double mu : {0.15, 0.4, 0.9}) {
        NSL::Parameter p = params(mu);
        NSL::Action::PPPGaugeAction<Type> Sg(V, p);
        FermionAction Sf(lattice, p);
        NSL::Action::Action S = Sg + Sf;
        const double alpha = delta * mu;
        for (int sample = 0; sample < 4; ++sample) {
            NSL::Tensor<Type> phi(Nt, Nx);
            phi.randn();
            phi.imag() = 0;
            phi *= std::sqrt(delta * 4.);
            NSL::Tensor<Type> shifted(phi, true);
            shifted.imag() = alpha;

            NSL::Configuration<Type> c0{{"phi", phi}}, c1{{"phi", shifted}};
            const Type d = S(c1) - S0(c0);
            const double sumVinvPhi = torch::matmul(torch::real(torch::Tensor(phi)), Vinv1).sum().item<double>();
            const Type expected(-0.5 * beta * mu * mu * oneVinvOne, mu * sumVinvPhi);
            const Type r = d - expected;
            const double im = std::remainder(NSL::imag(r), 2 * M_PI);       // log det branches
            const double dev = std::hypot(NSL::real(r), im);
            worstS = std::max(worstS, dev);
            INFO("mu " << mu << ", sample " << sample << ": dS = " << d << ", expected " << expected);
            REQUIRE(dev < 1e-9 * std::max(1.0, std::abs(NSL::real(S0(c0)))));

            // the offset is not trivially irrelevant: at offset 0 the mu-dependence is not a pure phase
            NSL::Configuration<Type> c2{{"phi", phi}};
            worstOff = std::max(worstOff, std::abs(NSL::real(S(c2) - S0(c0))));

            // the force F = -dS/dphi: F(phi + i alpha; mu) - F(phi; 0) = -i mu V^-1 1 on every slice
            const torch::Tensor f1 = torch::Tensor(S.force(c1)["phi"]);
            const torch::Tensor f0 = torch::Tensor(S0.force(c0)["phi"]);
            const torch::Tensor want = torch::complex(torch::zeros({int64_t(Nt), int64_t(Nx)}, torch::kDouble),
                                                      mu * Vinv1.unsqueeze(0).expand({int64_t(Nt), int64_t(Nx)}));
            const double devF = (f1 - f0 + want).abs().max().item<double>();
            worstF = std::max(worstF, devF);
            INFO("force: max |F1 - F0 + i mu V^-1 1| = " << devF);
            REQUIRE(devF < 1e-9 * std::max(1.0, f0.abs().max().item<double>()));
        }
    }
    WARN("max deviation: action " << worstS << ", force " << worstF << "; |Re dS| at offset 0 (should be O(1)): " << worstOff);
    REQUIRE(worstOff > 1e-3);
}
