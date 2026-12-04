#include "../test.hpp"

//! \file test_hubbardExp_blocked.cpp
//! HubbardExp with forceScan = "blocked" against the default "tree": gradLogDetM and logDetM agree to
//! rounding for every block size (including blocks that do not divide Nt), both species, mu != 0 and a
//! complex field; "blocked" does not allocate the (Nt, Nx, Nx) tree buffers, and copies share them.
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

    // a copy made before the first tree force uses the buffers the original allocates
    Probe c(lattice, 8, 2.0);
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
