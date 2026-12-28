#include "../test.hpp"
#include <filesystem>
#include <map>
#include <memory>

// NSL::Measure::Hubbard::FermionPropagator::compute (src/NSL/Measurements/Hubbard/fermionPropagator.tpp) returns
// in memory the spatial propagators that measure() writes to the h5 file: the same values, for both species, on a
// 4-site ring; also for source times without 0 (the diagonal then still uses source time 0, as in measure()).

namespace {
typedef NSL::complex<double> Type;

double maxAbsDiff(NSL::Tensor<Type> a, NSL::Tensor<Type> b){
    return (torch::Tensor(a) - torch::Tensor(b)).abs().max().template item<double>();
}
} // namespace

TEST_CASE("FermionPropagator: compute equals measure", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 4, Nsrc = 3;            // source times 0, 3, 6 (step ceil(8/3) = 3)
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;
    params["Number Time Sources"] = Nsrc;

    const std::string file = "test_fermionPropagator_compute.h5";
    std::filesystem::remove(file);
    NSL::H5IO h5(file, NSL::File::Truncate);

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.8;
    h5.write(phi, "ring/markovChain/0/phi");

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    Propagator invM(lattice, params, h5);
    invM.hfm_.stabilityMethod = "QR";
    invM.measure(0);

    const std::vector<NSL::size_t> sources = Propagator::sourceTimes(Nt, Nsrc);
    REQUIRE(sources == std::vector<NSL::size_t>{0, 3, 6});

    NSL::Tensor<Type> stored(Nt, Nx, Nx);
    auto read = [&](const std::string & species, const std::string & component){
        h5.read(stored, fmt::format("ring/markovChain/0/propagator/spatial/{}/{}", species, component));
        return NSL::Tensor<Type>(stored, true);
    };

    for (const NSL::Hubbard::Species species: {NSL::Hubbard::Particle, NSL::Hubbard::Hole}) {
        const std::string name = species == NSL::Hubbard::Particle ? "particle" : "hole";
        INFO("species " << name);
        const auto out = invM.compute(phi, species, sources);
        REQUIRE(out.column.size() == sources.size());
        REQUIRE(out.row.size() == sources.size());
        for (std::size_t i = 0; i < sources.size(); ++i) {
            INFO("source time " << sources[i]);
            CHECK(maxAbsDiff(out.column[i], read(name, fmt::format("invM[t,{}]", sources[i]))) == 0.);
            CHECK(maxAbsDiff(out.row[i], read(name, fmt::format("invM[{},t]", sources[i]))) == 0.);
        }
        CHECK(maxAbsDiff(out.diagonal, read(name, "invM[t,t]")) == 0.);
    }

    // a source list without 0
    const auto single = invM.compute(phi, NSL::Hubbard::Particle, {3});
    CHECK(maxAbsDiff(single.column[0], read("particle", "invM[t,3]")) == 0.);
    CHECK(maxAbsDiff(single.row[0], read("particle", "invM[3,t]")) == 0.);
    CHECK(maxAbsDiff(single.diagonal, read("particle", "invM[t,t]")) == 0.);

    // the results are copies: a later computation does not change them
    const auto first = invM.compute(phi, NSL::Hubbard::Particle, {0});
    NSL::Tensor<Type> keep(first.column[0], true);
    NSL::Tensor<Type> other(Nt, Nx);
    other.randn();
    other.imag() = 0;
    invM.compute(other, NSL::Hubbard::Particle, {0});
    CHECK(maxAbsDiff(first.column[0], keep) == 0.);

    REQUIRE_THROWS(invM.compute(phi, NSL::Hubbard::Particle, {Nt}));
    std::filesystem::remove(file);
}

// The t > 0 steps run over blocks of time slices (params["time chunk"]; by default as many as fit 512 MiB per
// temporary, i.e. all Nt - 1 here). Blocks of 1, 3 and 7 slices give the same propagators as one block, for both
// species and both stability methods: only memory and speed depend on the block size.
TEST_CASE("FermionPropagator: time blocks give the same propagators", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 4;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;
    params["Number Time Sources"] = NSL::size_t(1);

    const std::string file = "test_fermionPropagator_blocks.h5";
    std::filesystem::remove(file);
    NSL::H5IO h5(file, NSL::File::Truncate);

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.8;

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    const std::vector<NSL::size_t> sources = {0, 3, 6};
    for (const std::string method: {"QR", "SVD"}) {
        Propagator whole(lattice, params, h5);
        whole.hfm_.stabilityMethod = method;
        for (const NSL::size_t chunk: {NSL::size_t(1), NSL::size_t(3), NSL::size_t(7)}) {
            NSL::Parameter p = params;
            p["time chunk"] = chunk;
            Propagator blocked(lattice, p, h5);
            blocked.hfm_.stabilityMethod = method;
            for (const NSL::Hubbard::Species species: {NSL::Hubbard::Particle, NSL::Hubbard::Hole}) {
                INFO(method << ", time chunk " << chunk << ", species " << int(species));
                const auto a = whole.compute(phi, species, sources);
                const auto b = blocked.compute(phi, species, sources);
                for (std::size_t i = 0; i < sources.size(); ++i) {
                    CHECK(maxAbsDiff(a.column[i], b.column[i]) < 1e-12);
                    CHECK(maxAbsDiff(a.row[i], b.row[i]) < 1e-12);
                }
                CHECK(maxAbsDiff(a.diagonal, b.diagonal) < 1e-12);
            }
        }
    }
    NSL::Parameter bad = params;
    bad["time chunk"] = NSL::size_t(0);
    Propagator zero(lattice, bad, h5);
    REQUIRE_THROWS(zero.compute(phi, NSL::Hubbard::Particle, sources));
    std::filesystem::remove(file);
}

// params["propagator storage"] = "host" keeps the U, V factors of PI and SIGMA in host memory (pinned for CUDA) and
// copies blocks of them to the device; the propagators are the same as with device storage, also with time blocks.
// An unknown storage value is an error.
TEST_CASE("FermionPropagator: host storage gives the same propagators", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 4;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;
    params["Number Time Sources"] = NSL::size_t(1);

    const std::string file = "test_fermionPropagator_storage.h5";
    std::filesystem::remove(file);
    NSL::H5IO h5(file, NSL::File::Truncate);

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.8;

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    const std::vector<NSL::size_t> sources = {0, 5};
    for (const std::string method: {"QR", "SVD"}) {
        Propagator device(lattice, params, h5);
        device.hfm_.stabilityMethod = method;
        for (const NSL::size_t chunk: {NSL::size_t(1), NSL::size_t(7)}) {
            NSL::Parameter p = params;
            p["propagator storage"] = std::string("host");
            p["time chunk"] = chunk;
            Propagator host(lattice, p, h5);
            host.hfm_.stabilityMethod = method;
            REQUIRE(static_cast<torch::Tensor>(host.PI_U_).device() == torch::Device(torch::kCPU));
            for (const NSL::Hubbard::Species species: {NSL::Hubbard::Particle, NSL::Hubbard::Hole}) {
                INFO(method << ", time chunk " << chunk << ", species " << int(species));
                const auto a = device.compute(phi, species, sources);
                const auto b = host.compute(phi, species, sources);
                for (std::size_t i = 0; i < sources.size(); ++i) {
                    CHECK(maxAbsDiff(a.column[i], b.column[i]) < 1e-12);
                    CHECK(maxAbsDiff(a.row[i], b.row[i]) < 1e-12);
                }
                CHECK(maxAbsDiff(a.diagonal, b.diagonal) < 1e-12);
            }
        }
    }
    NSL::Parameter bad = params;
    bad["propagator storage"] = std::string("disk");
    REQUIRE_THROWS(Propagator(lattice, bad, h5));
    std::filesystem::remove(file);
}

// params["dressed sources"] = true adds, for the particles, the propagators whose source vectors carry the field of
// their time slice, d_s(x) = phi(s, x) - mean_x phi(s, x): V^+ invM[t, s] d_s V, V^+ d_s invM[s, t] V and V^+ d_s V, with
// the spatial propagators of compute() and the stored eigenvectors V. The other components do not change (bitwise),
// also when the dressed ones are added later to a file measured without them; the holes and the free theory have none.
TEST_CASE("FermionPropagator: dressed source vectors in the eigenbasis", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 6, Nsrc = 3;            // source times 0, 3, 6
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;
    params["Number Time Sources"] = Nsrc;                  // the default window: HOMO-1, HOMO, LUMO with partners

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.8;

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    auto measure = [&](const std::string & file, const std::vector<bool> & runs){
        std::filesystem::remove(file);
        auto h5 = std::make_unique<NSL::H5IO>(file, NSL::File::Truncate);
        NSL::Tensor<Type> field(phi, true);
        h5->write(field, "ring/markovChain/0/phi");
        for (const bool dressed: runs) {
            NSL::Parameter p = params;
            p["dressed sources"] = dressed;
            Propagator invM(lattice, p, *h5);
            invM.hfm_.stabilityMethod = "QR";
            invM.measureEigenbasis(0);
        }
        return h5;
    };
    const std::string fileA = "test_fermionPropagator_dressed_a.h5", fileB = "test_fermionPropagator_dressed_b.h5",
        fileC = "test_fermionPropagator_dressed_c.h5";
    auto plain = measure(fileA, {false}), both = measure(fileB, {true}), later = measure(fileC, {false, true});

    const std::string base = "ring/markovChain/0/propagator/eigenbasis/";
    auto read = [&](NSL::H5IO & h5, const std::string & node){
        NSL::Tensor<Type> x;
        h5.read(x, node);
        return static_cast<torch::Tensor>(x).clone();
    };
    const torch::Tensor V = read(*both, "ring/Meta/propagator/eigenbasis/eigenvectors");
    const torch::Tensor Vh = V.conj().transpose(0, 1);
    REQUIRE(V.size(0) == int64_t(Nx));

    Propagator spatial(lattice, params, *plain);
    spatial.hfm_.stabilityMethod = "QR";
    const std::vector<NSL::size_t> sources = Propagator::sourceTimes(Nt, Nsrc);
    const auto G = spatial.compute(phi, NSL::Hubbard::Particle, sources);
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const NSL::size_t s = sources[i];
        INFO("source time " << s);
        torch::Tensor d = static_cast<torch::Tensor>(phi).select(0, int64_t(s)).clone();
        d = d - d.mean();
        const torch::Tensor D = torch::diag(d);
        const torch::Tensor column = torch::matmul(torch::matmul(Vh, torch::matmul(static_cast<torch::Tensor>(G.column[i]), D)), V);
        const torch::Tensor row = torch::matmul(torch::matmul(Vh, torch::matmul(D, static_cast<torch::Tensor>(G.row[i]))), V);
        const torch::Tensor source = torch::matmul(torch::matmul(Vh, D), V);
        for (NSL::H5IO * h5: {both.get(), later.get()}) {
            const std::string node = base + "particle/dressed/";
            CHECK((read(*h5, node + fmt::format("invM[t,{}]", s)) - column).abs().max().item<double>() < 1e-12);
            CHECK((read(*h5, node + fmt::format("invM[{},t]", s)) - row).abs().max().item<double>() < 1e-12);
            CHECK((read(*h5, node + fmt::format("d[{}]", s)) - source).abs().max().item<double>() < 1e-13);
        }
        CHECK(column.abs().max().item<double>() > 1e-2);
    }

    // the other components are the same with and without the option
    std::vector<std::string> components = {"invM[t,t]", "diag(invM[t,t])", "Q"};
    for (const NSL::size_t s: sources) { components.push_back(fmt::format("invM[t,{}]", s)); components.push_back(fmt::format("invM[{},t]", s)); }
    for (const std::string species: {"particle/", "hole/"}) {
        for (const std::string & c: components) {
            INFO(species << c);
            if (c == "Q") {
                std::vector<std::complex<double>> q(3);
                std::size_t k = 0;
                for (NSL::H5IO * h5: {plain.get(), both.get(), later.get()}) { h5->getFile().getDataSet(base + species + c).read(q[k++]); }
                CHECK(q[0] == q[1]); CHECK(q[0] == q[2]);
                continue;
            }
            const torch::Tensor a = read(*plain, base + species + c);
            CHECK(torch::equal(a, read(*both, base + species + c)));
            CHECK(torch::equal(a, read(*later, base + species + c)));
        }
    }
    CHECK_FALSE(plain->exist(base + "particle/dressed"));
    for (NSL::H5IO * h5: {both.get(), later.get()}) {
        CHECK_FALSE(h5->exist(base + "hole/dressed"));
        CHECK_FALSE(h5->exist("ring/NonInteracting/propagator/eigenbasis/particle/dressed"));
    }
    for (const std::string & f: {fileA, fileB, fileC}) { std::filesystem::remove(f); }
}

// params["all time sources"] = true: the propagators from every time slice s to the sinks T = 0 ... T_max slices later and
// earlier, carried from the equal-time propagators by plain multiplication, are the entries of the stable columns and
// rows of compute() for every s, with the antiperiodic signs, at mu != 0 (which enters the factors) and with the dressed
// source vectors. Without time sources only they and the equal-time components are measured, for the particles; the
// other components never change, a shorter stored range is replaced and a longer one kept.
TEST_CASE("FermionPropagator: every time slice as a source", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 6;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.3;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;

    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    phi *= 0.8;

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    // a run: number of time sources, all time sources, dressed sources, max tau (0: the default)
    struct Run { NSL::size_t sources; bool all, dressed; double maxTau; };
    auto measure = [&](NSL::H5IO & h5, const Run & run){
        NSL::Parameter p = params;
        p["Number Time Sources"] = run.sources;
        p["all time sources"] = run.all;
        p["dressed sources"] = run.dressed;
        if (run.maxTau > 0) { p["max tau"] = run.maxTau; }
        Propagator invM(lattice, p, h5);
        invM.hfm_.stabilityMethod = "QR";
        invM.measureEigenbasis(0);
    };
    std::vector<std::string> files;
    auto open = [&](const std::string & name){
        files.push_back(fmt::format("test_fermionPropagator_all_{}.h5", name));
        std::filesystem::remove(files.back());
        auto h5 = std::make_unique<NSL::H5IO>(files.back(), NSL::File::Truncate);
        NSL::Tensor<Type> field(phi, true);
        h5->write(field, "ring/markovChain/0/phi");
        return h5;
    };
    auto read = [&](NSL::H5IO & h5, const std::string & node){
        NSL::Tensor<Type> x;
        h5.read(x, node);
        return static_cast<torch::Tensor>(x).clone();
    };
    auto plain = open("plain"), both = open("both"), alone = open("alone"), later = open("later");
    measure(*plain, {2, false, false, 0.});
    measure(*both, {2, true, true, 0.});                   // 24/W = 12 > beta/2: every tau, T_max = Nt/2
    measure(*alone, {0, true, false, 0.});
    measure(*later, {2, false, false, 0.});
    measure(*later, {2, true, false, 0.5});                // T_max = 2
    const std::string base = "ring/markovChain/0/propagator/eigenbasis/", all = base + "particle/allTimeSources/";
    CHECK(read(*later, all + "invM[s+T,s]").size(1) == 3);
    measure(*later, {2, true, true, 1.0});                 // T_max = 4: measured again
    CHECK(read(*later, all + "invM[s+T,s]").size(1) == 5);
    measure(*later, {2, true, true, 0.5});                 // the longer range is kept
    CHECK(read(*later, all + "invM[s,s+T]").size(1) == 5);

    const torch::Tensor V = read(*both, "ring/Meta/propagator/eigenbasis/eigenvectors");
    const torch::Tensor Vh = V.conj().transpose(0, 1);
    Propagator spatial(lattice, params, *plain);
    spatial.hfm_.stabilityMethod = "QR";
    std::vector<NSL::size_t> every;
    for (NSL::size_t s = 0; s < Nt; ++s) { every.push_back(s); }
    const auto G = spatial.compute(phi, NSL::Hubbard::Particle, every);
    auto project = [&](const torch::Tensor & x){ return torch::matmul(torch::matmul(Vh, x), V); };
    double largest = 0;
    for (NSL::H5IO * h5: {both.get(), alone.get(), later.get()}) {
        const bool dressed = h5 != alone.get();
        const torch::Tensor F = read(*h5, all + "invM[s+T,s]"), B = read(*h5, all + "invM[s,s+T]");
        REQUIRE(F.sizes() == torch::IntArrayRef({int64_t(Nt), int64_t(Nt / 2 + 1), V.size(1), V.size(1)}));
        REQUIRE(B.sizes() == F.sizes());
        std::map<std::string, torch::Tensor> x;
        if (dressed) {
            for (const std::string n: {"invM[s+T,s]d[s]", "d[s]invM[s,s+T]", "d[s+T]invM[s+T,s]", "invM[s,s+T]d[s+T]", "d[s]"}) {
                x[n] = read(*h5, all + "dressed/" + n);
            }
        }
        auto field = [&](int64_t t){
            const torch::Tensor d = static_cast<torch::Tensor>(phi).select(0, t).clone();
            return torch::diag(d - d.mean());
        };
        for (int64_t s = 0; s < int64_t(Nt); ++s) {
            const torch::Tensor d = field(s);
            for (int64_t T = 0; T <= int64_t(Nt / 2); ++T) {
                INFO("source " << s << ", T = " << T);
                const torch::Tensor c = static_cast<torch::Tensor>(G.column[s]).select(0, (s + T) % Nt);
                const torch::Tensor r = static_cast<torch::Tensor>(G.row[s]).select(0, (s + T) % Nt);
                CHECK((F[s][T] - project(c)).abs().max().item<double>() < 1e-11);
                CHECK((B[s][T] - project(r)).abs().max().item<double>() < 1e-11);
                largest = std::max(largest, F[s][T].abs().max().item<double>());
                if (dressed) {
                    const torch::Tensor e = field((s + T) % Nt);
                    CHECK((x["invM[s+T,s]d[s]"][s][T] - project(torch::matmul(c, d))).abs().max().item<double>() < 1e-11);
                    CHECK((x["d[s]invM[s,s+T]"][s][T] - project(torch::matmul(d, r))).abs().max().item<double>() < 1e-11);
                    CHECK((x["d[s+T]invM[s+T,s]"][s][T] - project(torch::matmul(e, c))).abs().max().item<double>() < 1e-11);
                    CHECK((x["invM[s,s+T]d[s+T]"][s][T] - project(torch::matmul(r, e))).abs().max().item<double>() < 1e-11);
                }
            }
            if (dressed) { CHECK((x["d[s]"][s] - project(d)).abs().max().item<double>() < 1e-13); }
        }
    }
    CHECK(largest > 0.1);

    // the other components are bitwise the same; without time sources there are no columns, rows and holes
    for (const std::string species: {"particle/", "hole/"}) {
        for (const std::string c: {"invM[t,t]", "diag(invM[t,t])", "invM[t,0]", "invM[0,t]", "invM[t,4]", "invM[4,t]"}) {
            INFO(species << c);
            const torch::Tensor a = read(*plain, base + species + c);
            CHECK(torch::equal(a, read(*both, base + species + c)));
            CHECK(torch::equal(a, read(*later, base + species + c)));
            const bool equalTime = c.find("invM[t,t]") != std::string::npos;
            if (species == "particle/" && equalTime) { CHECK(torch::equal(a, read(*alone, base + species + c))); }
            else { CHECK_FALSE(alone->exist(base + species + c)); }
        }
    }
    CHECK(alone->exist(base + "particle/Q"));
    CHECK_FALSE(plain->exist(all));
    CHECK_FALSE(alone->exist(all + "dressed"));
    CHECK_FALSE(both->exist(base + "hole/allTimeSources"));
    CHECK_FALSE(both->exist("ring/NonInteracting/propagator/eigenbasis/particle/allTimeSources"));

    // a stored field phi = 0 is the free theory: nothing to add, and the run goes on to the other configurations
    auto cold = open("cold");
    NSL::Tensor<Type> zero(Nt, Nx), field(phi, true);
    cold->write(zero, "ring/markovChain/1/phi");
    cold->write(field, "ring/markovChain/2/phi");
    measure(*cold, {0, true, false, 0.});
    CHECK_FALSE(cold->exist("ring/markovChain/1/propagator"));
    CHECK(cold->exist("ring/markovChain/2/propagator/eigenbasis/particle/allTimeSources/invM[s,s+T]"));

    // errors: no time sources without all of them, and a range below one time slice
    REQUIRE_THROWS(measure(*plain, {0, false, false, 0.}));
    REQUIRE_THROWS(measure(*plain, {2, true, false, 0.1}));
    for (const std::string & f: files) { std::filesystem::remove(f); }
}

// A component whose write was interrupted (no attributes, or 'shape' without the last attribute 'type', and wrong
// values; seen on JURECA when the disk quota was hit) is measured again by a rerun of measure(), not kept.
TEST_CASE("FermionPropagator: an incomplete component is measured again", "[Measurements,propagator]") {
    const NSL::size_t Nt = 8, Nx = 4, Nsrc = 2;
    NSL::Lattice::Ring<Type> lattice(Nx);
    NSL::Parameter params;
    params["name"] = std::string("ring");
    params["beta"] = 2.;
    params["Nt"] = Nt;
    params["Nx"] = Nx;
    params["mu"] = 0.;
    params["device"] = NSL::Device("CPU");
    params["overwrite"] = false;
    params["Number Time Sources"] = Nsrc;

    const std::string file = "test_fermionPropagator_incomplete.h5";
    std::filesystem::remove(file);
    NSL::H5IO h5(file, NSL::File::Truncate);
    NSL::Tensor<Type> phi(Nt, Nx);
    phi.randn();
    phi.imag() = 0;
    h5.write(phi, "ring/markovChain/0/phi");

    using Propagator = NSL::Measure::Hubbard::FermionPropagator<
        Type, decltype(lattice), NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)>>;
    Propagator invM(lattice, params, h5);
    invM.hfm_.stabilityMethod = "QR";
    invM.measure(0);

    const std::string base = "ring/markovChain/0/propagator/spatial/";
    const std::vector<std::string> damaged = {base + "particle/invM[t,4]", base + "hole/invM[0,t]"};
    std::vector<NSL::Tensor<Type>> before;
    NSL::Tensor<Type> stored(Nt, Nx, Nx);
    for (const std::string & node: damaged) {
        h5.read(stored, node);
        before.push_back(NSL::Tensor<Type>(stored, true));
    }
    h5.read(stored, base + "particle/invM[t,0]");
    const NSL::Tensor<Type> untouched(stored, true);

    // replace both by an interrupted write: wrong values; no attributes / only 'shape'
    HighFive::File & f = h5.getFile();
    const std::vector<std::complex<double>> garbage(Nt * Nx * Nx, std::complex<double>(7., -3.));
    for (std::size_t i = 0; i < damaged.size(); ++i) {
        f.unlink(damaged[i]);
        HighFive::DataSet ds = f.createDataSet<std::complex<double>>(damaged[i], HighFive::DataSpace::From(garbage));
        ds.write(garbage);
        if (i == 1) {
            const std::vector<NSL::size_t> shape = {NSL::size_t(Nt), NSL::size_t(Nx), NSL::size_t(Nx)};
            ds.createAttribute<int>("shape", HighFive::DataSpace::From(shape)).write(shape);
        }
    }
    f.flush();
    REQUIRE_FALSE(NSL::Measure::Hubbard::PropagatorTools::complete(f, damaged[0]));
    REQUIRE_FALSE(NSL::Measure::Hubbard::PropagatorTools::complete(f, damaged[1]));
    REQUIRE(NSL::Measure::Hubbard::PropagatorTools::complete(f, base + "particle/invM[t,0]"));

    invM.measure(0);
    for (std::size_t i = 0; i < damaged.size(); ++i) {
        INFO(damaged[i]);
        CHECK(NSL::Measure::Hubbard::PropagatorTools::complete(f, damaged[i]));
        h5.read(stored, damaged[i]);
        CHECK(maxAbsDiff(stored, before[i]) == 0.);
    }
    h5.read(stored, base + "particle/invM[t,0]");
    CHECK(maxAbsDiff(stored, untouched) == 0.);
    std::filesystem::remove(file);
}

namespace {
//! a batch of b graded n x n matrices diag(r) A diag(c), r and c log-uniform in [e^-g, e^g]
torch::Tensor gradedBatch(int64_t b, int64_t n, double g, torch::Device device){
    torch::manual_seed(7);
    const auto opt = torch::TensorOptions().dtype(torch::kFloat64);
    const torch::Tensor A = torch::randn({b, n, n}, opt.dtype(torch::kComplexDouble));
    const torch::Tensor r = torch::exp((2 * torch::rand({b, n, 1}, opt) - 1) * g);
    const torch::Tensor c = torch::exp((2 * torch::rand({b, 1, n}, opt) - 1) * g);
    return (r * A * c).to(device);
}

//! max over columns of ||U D V e_j - M e_j|| / ||M e_j|| (columns with ||M e_j|| > 0)
double columnError(const torch::Tensor & M, const NSL::Tensor<Type> & U, const NSL::Tensor<Type> & D, const NSL::Tensor<Type> & V){
    const torch::Tensor R = torch::Tensor(D).unsqueeze(-1) * torch::Tensor(V);
    const torch::Tensor num = torch::linalg_vector_norm(torch::matmul(torch::Tensor(U), R) - M, 2, {-2}, false, c10::nullopt);
    const torch::Tensor den = torch::linalg_vector_norm(M, 2, {-2}, false, c10::nullopt);
    return (num / den).masked_select(den > 0).max().cpu().template item<double>();
}
} // namespace

TEST_CASE("PropagatorTools: the equilibrated UDT equals the LAPACK UDT", "[Measurements,propagator]") {
    // graded batches like the measurement's products (|x| up to e^+-2g); the column scaling is exact, so the
    // factors agree with NSL::LinAlg::udt to rounding
    for (double g : {1.0, 30.0, 150.0}) {
        const torch::Tensor M = gradedBatch(3, 24, g, torch::kCPU);
        const NSL::Tensor<Type> Mt(M);
        auto [U, D, V] = NSL::Measure::Hubbard::PropagatorTools::udtEquilibrated(Mt);
        auto [U0, D0, V0] = NSL::LinAlg::udt(Mt);
        INFO(fmt::format("grading e^+-{}", g));
        const torch::Tensor d = torch::Tensor(D), d0 = torch::Tensor(D0);
        CHECK(((d - d0).abs() / d0.abs()).max().item<double>() < 1e-10);
        CHECK(columnError(M, U, D, V) < 1e-12);
        CHECK(columnError(M, U0, D0, V0) < 1e-12);
    }
}

TEST_CASE("PropagatorTools: the device QR on the GPU", "[Measurements,propagator,GPU]") {
    if (!torch::cuda::is_available()) {
        WARN("no CUDA device: GPU test skipped");
        return;
    }
    // Backward error and orthogonality of the device factors; D agrees with the host only for a well-conditioned
    // matrix (the small R_kk of a strongly graded one depend on the rounding of the implementation, LAPACK or CUDA).
    namespace PT = NSL::Measure::Hubbard::PropagatorTools;
    const bool saved = PT::deviceQR;   // restored at the end: later tests see the default
    for (double g : {1.0, 10.0, 30.0}) {
        const torch::Tensor M = gradedBatch(5, 64, g, torch::kCUDA);
        const NSL::Tensor<Type> Mt(M);
        PT::deviceQR = true;
        auto [U, D, V] = PT::udt(Mt);
        PT::deviceQR = false;
        auto [U0, D0, V0] = PT::udt(Mt);
        INFO(fmt::format("grading e^+-{}", g));
        const torch::Tensor u = torch::Tensor(U);
        CHECK(u.is_cuda());
        CHECK(columnError(M, U, D, V) < 1e-12);
        const torch::Tensor eye = torch::eye(64, u.options());
        CHECK((torch::matmul(u.mH(), u) - eye).abs().max().cpu().item<double>() < 1e-12);
        if (g == 1.0) {
            const torch::Tensor d = torch::Tensor(D), d0 = torch::Tensor(D0);
            CHECK(((d - d0).abs() / d0.abs()).max().cpu().item<double>() < 1e-10);
        }
    }
    // |x| from 1e-174 to 1e174: the trailing block of a column falls below 1e-154 during the elimination and torch's
    // CUDA QR returns NaN even with the column scaling; udt then recomputes on the host and returns its result
    {
        const torch::Tensor M = gradedBatch(5, 64, 200.0, torch::kCUDA);
        const NSL::Tensor<Type> Mt(M);
        auto [Ue, De, Ve] = PT::udtEquilibrated(Mt);
        PT::deviceQR = true;
        auto [U, D, V] = PT::udt(Mt);
        PT::deviceQR = false;
        auto [U0, D0, V0] = PT::udt(Mt);
        const bool deviceFinite = torch::isfinite(torch::Tensor(Ue)).all().item<bool>()
            && torch::isfinite(torch::Tensor(Ve)).all().item<bool>();
        if (!deviceFinite) {
            CHECK(torch::equal(torch::Tensor(U), torch::Tensor(U0)));
            CHECK(torch::equal(torch::Tensor(V), torch::Tensor(V0)));
        } else {
            WARN("the device QR stayed finite at grading e^+-200: fallback not exercised");
        }
    }
    PT::deviceQR = saved;
}
