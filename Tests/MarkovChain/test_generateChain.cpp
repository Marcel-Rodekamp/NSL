#include "../test.hpp"
#include <filesystem>

// generate<Chain::AllStates> keeps the configuration of the last state only: the others are in the h5 file.
// Before 2026-12-21 every stored state kept its (Nt, Nx) field for the whole run, which made the GPU memory of
// long production runs grow (the trion tubes: about 5 GB in 14 h at 1524 sites, N_t = 288).

namespace {

typedef NSL::complex<double> Type;
const NSL::size_t Nt = 8, Nx = 4;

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

NSL::Parameter ringParams() {
    NSL::Parameter params;
    params["beta"] = Type(2.);
    params["U"] = Type(4.);
    params["mu"] = 0.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    return params;
}

// the states of a chain: only the last one has a configuration, and it is the one stored last in the file
void checkChain(const std::vector<NSL::MCMC::MarkovState<Type>> & MC, NSL::size_t first, NSL::H5IO & h5,
                const NSL::MCMC::MarkovState<Type> & templateState) {
    const NSL::size_t n = MC.size();
    for (NSL::size_t k = first; k + 1 < n; ++k) {
        INFO("state " << k);
        REQUIRE(MC[k].configuration.empty());
        REQUIRE(h5.exist(fmt::format("markovChain/{}", k)));
    }
    REQUIRE(MC[n - 1].configuration.count("phi") == 1);
    NSL::MCMC::MarkovState<Type> back = templateState;
    h5.read(back, "markovChain", int(n - 1));
    REQUIRE(torch::equal(torch::Tensor(back.configuration["phi"]), torch::Tensor(MC[n - 1].configuration.at("phi"))));
    REQUIRE(NSL::MCMC::getAcceptanceRate(MC) >= 0.);
}

} // namespace

TEST_CASE("generate<AllStates>: only the last state keeps its configuration", "[MarkovChain]") {
    NSL::Parameter params = ringParams();
    NSL::Lattice::Ring<Type> lattice(Nx);
    const NSL::Tensor<double> V = ringV(4.);
    NSL::Action::PPPGaugeAction<Type> S_gauge(V, params);
    NSL::Action::HubbardFermionAction<Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>
        S_fermion(lattice, params);
    NSL::Action::Action S = S_gauge + S_fermion;
    NSL::Integrator::ExactFourierAcceleration integrator(S, S_gauge, M_PI / 2, 4);

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.5;
    NSL::Configuration<Type> config{{"phi", phi}};
    const NSL::MCMC::MarkovState<Type> start(config, S(config), 1.0, 0, true);

    SECTION("RadialHMC, new chain and continued chain") {
        const std::string file = "test_generateChain_radial.h5";
        std::filesystem::remove(file);
        {
            NSL::H5IO h5(file);
            NSL::MCMC::RadialHMC hmc(integrator, S, h5);
            NSL::MCMC::MarkovState<Type> state = start;
            auto MC = hmc.template generate<NSL::MCMC::Chain::AllStates>(state, 6, 1, 1, 0.1, 1, "markovChain");
            REQUIRE(MC.size() == 6);
            checkChain(MC, 0, h5, start);
            // continuing reads the last stored configuration from the file
            state = start;
            auto MC2 = hmc.template generate<NSL::MCMC::Chain::AllStates>(state, 9, 1, 1, 0.1, 1, "markovChain");
            REQUIRE(MC2.size() == 9);
            checkChain(MC2, 5, h5, start);
        }
        std::filesystem::remove(file);
    }

    SECTION("HMC") {
        const std::string file = "test_generateChain_hmc.h5";
        std::filesystem::remove(file);
        {
            NSL::H5IO h5(file);
            NSL::MCMC::HMC hmc(integrator, S, h5);
            auto MC = hmc.template generate<NSL::MCMC::Chain::AllStates>(start, 6, 1, "markovChain");
            REQUIRE(MC.size() == 6);
            checkChain(MC, 0, h5, start);
        }
        std::filesystem::remove(file);
    }
}
