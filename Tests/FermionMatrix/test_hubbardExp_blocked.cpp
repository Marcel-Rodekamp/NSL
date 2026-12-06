#include "../test.hpp"

//! \file test_hubbardExp_blocked.cpp
//! HubbardExp with forceScan = "blocked" (the default) against "tree": gradLogDetM and logDetM agree to
//! rounding for every block size (including blocks that do not divide Nt), both species, mu != 0 and a
//! complex field; blocked is exact (to rounding) for a free field at large beta, where the products span
//! exp(+-72); "blocked" does not allocate the (Nt, Nx, Nx) tree buffers, and copies share them.
//! The [GPU] case compares blocked on the GPU with tree on the CPU and is skipped without CUDA.

namespace {

typedef NSL::complex<double> Type;
typedef NSL::Lattice::Ring<Type> LatticeType;

//! exposes whether the shared tree buffers were allocated
struct Probe : NSL::FermionMatrix::HubbardExp<Type, LatticeType> {
    using NSL::FermionMatrix::HubbardExp<Type, LatticeType>::HubbardExp;
    bool treeBuffersAllocated() { return this->treeBuffers_->allocated; }
};

//! max |a - b| / max(1, max |a|)
double relDiff(const NSL::Tensor<Type> & a, const NSL::Tensor<Type> & b){
    const double scale = std::max(1.0, double(NSL::LinAlg::max(NSL::LinAlg::abs(a))));
    return double(NSL::LinAlg::max(NSL::LinAlg::abs(a - b))) / scale;
}

//! |a - b| with the imaginary parts compared mod 2 pi, relative to max(1, |a|)
double logDetDiff(const Type & a, const Type & b){
    const Type d = a - b;
    const double im = std::remainder(double(d.imag()), 6.28318530717959);
    return std::hypot(double(d.real()), im) / std::max(1.0, double(std::abs(a)));
}

//! a random field of size ~ sqrt(U delta) (U = 4), with imaginary part `offset`
NSL::Tensor<Type> randomField(NSL::size_t Nt, NSL::size_t Nx, double beta, double offset){
    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= std::sqrt(4.0 * beta / Nt);
    if (offset != 0) { phi.imag() = offset; }
    return phi;
}

} // namespace

TEST_CASE("HubbardExp: blocked force and logdet agree with the tree", "[fermionMatrixHubbardExp, blocked]") {
    const NSL::size_t Nx = GENERATE(6, 7);          // bipartite and not
    const double offset  = GENERATE(0.0, 0.1);      // real and complex field
    const double mu      = GENERATE(0.0, 0.3);
    const NSL::size_t Nt = 10;
    const double beta = 4.0;                         // delta = 0.4: products of a few slices are far from 1

    LatticeType lattice(Nx);
    const NSL::Tensor<Type> phi = randomField(Nt, Nx, beta, offset);

    for (auto species : {NSL::Hubbard::Species::Particle, NSL::Hubbard::Species::Hole}) {
        NSL::FermionMatrix::HubbardExp<Type, LatticeType> tree(lattice, Nt, beta, mu);
        tree.forceScan = "tree";
        tree.populate(phi, species);
        const NSL::Tensor<Type> gradTree(tree.gradLogDetM(), true);
        const Type logDetTree = tree.logDetM();

        // 1: no wrapping; 3, 4: last block shorter; 5: divides Nt; 10: one block; 0: the default
        for (NSL::size_t k : {1, 3, 4, 5, 10, 0}) {
            Probe blocked(lattice, Nt, beta, mu);
            blocked.forceScan = "blocked";
            blocked.blockSize = k;
            blocked.populate(phi, species);
            INFO(fmt::format("Nx = {}, offset = {}, mu = {}, species = {}, k = {} (effective {})",
                Nx, offset, mu, species == NSL::Hubbard::Species::Particle ? "particle" : "hole",
                k, blocked.effectiveBlockSize()));
            const double dGrad = relDiff(gradTree, blocked.gradLogDetM());
            const double dLogDet = logDetDiff(logDetTree, blocked.logDetM());
            INFO(fmt::format("force difference {:.2e}, logdet difference {:.2e}", dGrad, dLogDet));
            REQUIRE(dGrad < 1e-10);
            REQUIRE(dLogDet < 1e-10);
            REQUIRE(!blocked.treeBuffersAllocated());
        }
    }
}

TEST_CASE("HubbardExp: blocked force and logdet are exact for a free field at large beta", "[fermionMatrixHubbardExp, blocked]") {
    // perylene (20 sites) at beta kappa = 24, phi = 0: B_t = exp(delta K) exp(delta mu), so
    // G = (1 + exp(+-beta (K + mu)))^{-1} and logdet = sum log(1 + exp(+-beta (lambda + mu))) exactly.
    // The products span exp(+-72) with degenerate scales; without pre-pivoting the UDT gave G wrong by 1e-1.
    const YAML::Node yml = YAML::Load(R"(
system:
  name: perylene
  nions: 20
  hopping: 1
  positions: [[-2.5, -0.8660254038], [-2.5, 0.8660254038], [-2.0, -1.7320508076], [-2.0, 0.0], [-2.0, 1.7320508076],
              [-1.0, -1.7320508076], [-1.0, 0.0], [-1.0, 1.7320508076], [-0.5, -0.8660254038], [-0.5, 0.8660254038],
              [0.5, -0.8660254038], [0.5, 0.8660254038], [1.0, -1.7320508076], [1.0, 0.0], [1.0, 1.7320508076],
              [2.0, -1.7320508076], [2.0, 0.0], [2.0, 1.7320508076], [2.5, -0.8660254038], [2.5, 0.8660254038]]
  adjacency: [[0, 2], [0, 3], [1, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 8], [6, 8], [6, 9], [7, 9], [8, 10],
              [9, 11], [10, 12], [10, 13], [11, 13], [11, 14], [12, 15], [13, 16], [14, 17], [15, 18], [16, 18],
              [16, 19], [17, 19]]
)");
    typedef NSL::Lattice::Generic<Type> Perylene;
    Perylene lattice(yml);
    const NSL::size_t Nt = 96, Nx = 20;
    const double beta = 24.0;
    const double mu = GENERATE(0.0, 0.2);

    auto [lam, W] = torch::linalg_eigh(torch::Tensor(lattice.hopping_matrix()), "L");
    for (auto species : {NSL::Hubbard::Species::Particle, NSL::Hubbard::Species::Hole}) {
        const double sgn = (species == NSL::Hubbard::Species::Particle) ? 1. : -1.;
        const torch::Tensor x = sgn * beta * (lam + mu);                       // eigenvalues of log A
        const torch::Tensor G = torch::matmul(W * torch::sigmoid(-x).unsqueeze(0), W.mH());   // (1 + e^x)^{-1}
        const NSL::Tensor<Type> gradExact(torch::diagonal(G).unsqueeze(0).expand({NSL::size_t(Nt), NSL::size_t(Nx)}) * Type(0, 1));
        const Type logDetExact = torch::logaddexp(torch::zeros_like(x), x).sum().template item<Type>();

        for (NSL::size_t k : {1, 4, 0}) {
            NSL::FermionMatrix::HubbardExp<Type, Perylene> blocked(lattice, Nt, beta, mu);
            blocked.forceScan = "blocked";
            blocked.blockSize = k;
            blocked.populate(NSL::Tensor<Type>(Nt, Nx), species);   // phi = 0
            INFO(fmt::format("mu = {}, species = {}, k = {} (effective {})", mu,
                species == NSL::Hubbard::Species::Particle ? "particle" : "hole", k, blocked.effectiveBlockSize()));
            const double dGrad = relDiff(gradExact, blocked.gradLogDetM());
            const double dLogDet = logDetDiff(logDetExact, blocked.logDetM());
            INFO(fmt::format("force error {:.2e}, logdet error {:.2e}", dGrad, dLogDet));
            REQUIRE(dGrad < 1e-10);
            REQUIRE(dLogDet < 1e-10);
        }
    }
}

TEST_CASE("HubbardExp: default block size and shared tree buffers", "[fermionMatrixHubbardExp, blocked]") {
    LatticeType lattice(6);   // ring: Gershgorin bound 2
    // delta = 0.4: k = floor(6 / (2 * 0.4 * 2)) = 3
    Probe a(lattice, 10, 4.0);
    REQUIRE(a.defaultBlockSize() == 3);
    a.blockSize = 25;
    REQUIRE(a.effectiveBlockSize() == 10);   // clipped to Nt
    // delta = 0.01: the bound 6 / 0.04 = 150 is clipped to Nt
    Probe b(lattice, 10, 0.1);
    REQUIRE(b.defaultBlockSize() == 10);

    // blocked is the default for stabilityMethod QR; SVD and DIRECTINVERSE run the tree
    REQUIRE(a.forceScan == "blocked");
    for (std::string method : {"SVD", "DIRECTINVERSE"}) {
        Probe s(lattice, 8, 2.0);
        s.stabilityMethod = method;
        s.populate(randomField(8, 6, 2.0, 0.0));
        s.gradLogDetM();
        REQUIRE(s.treeBuffersAllocated());
    }
    Probe u(lattice, 8, 2.0);
    u.forceScan = "Tree";
    u.populate(randomField(8, 6, 2.0, 0.0));
    REQUIRE_THROWS(u.gradLogDetM());

    // a copy made before the first tree force uses the buffers the original allocates
    Probe c(lattice, 8, 2.0);
    c.forceScan = "tree";
    Probe d(c);
    REQUIRE(!d.treeBuffersAllocated());
    c.populate(randomField(8, 6, 2.0, 0.0));
    c.gradLogDetM();
    REQUIRE(c.treeBuffersAllocated());
    REQUIRE(d.treeBuffersAllocated());
}

TEST_CASE("HubbardExp: blocked force on the GPU agrees with the tree on the CPU", "[fermionMatrixHubbardExp, blocked, GPU]") {
    if (!torch::cuda::is_available()) {
        WARN("no CUDA device: GPU test skipped");
        return;
    }
    const NSL::size_t Nx = 12, Nt = 16;
    const double beta = 4.0, mu = 0.2;
    const NSL::Tensor<Type> phi = randomField(Nt, Nx, beta, 0.1);

    LatticeType latticeCPU(Nx);
    NSL::FermionMatrix::HubbardExp<Type, LatticeType> tree(latticeCPU, Nt, beta, mu);
    tree.forceScan = "tree";
    tree.populate(phi, NSL::Hubbard::Species::Particle);
    const NSL::Tensor<Type> gradTree(tree.gradLogDetM(), true);
    const Type logDetTree = tree.logDetM();

    LatticeType latticeGPU(Nx);
    latticeGPU.to(NSL::GPU());
    for (std::string scan : {"tree", "blocked"}) {
        NSL::FermionMatrix::HubbardExp<Type, LatticeType> gpu(latticeGPU, Nt, beta, mu);
        gpu.forceScan = scan;
        gpu.populate(NSL::Tensor<Type>(phi, true).to(NSL::GPU()), NSL::Hubbard::Species::Particle);
        const NSL::Tensor<Type> grad = NSL::Tensor<Type>(gpu.gradLogDetM(), true).to(NSL::CPU());
        INFO(fmt::format("forceScan = {}", scan));
        REQUIRE(relDiff(gradTree, grad) < 1e-10);
        REQUIRE(logDetDiff(logDetTree, gpu.logDetM()) < 1e-10);
    }
}
