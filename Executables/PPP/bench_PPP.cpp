/*! \file bench_PPP.cpp
 *  \brief Time and memory of the HubbardExp fermion force (and logdet) for a PPP system.
 *
 *  One variant per run, so that the peak memory belongs to that variant alone:
 *
 *      bench_PPP -f tube.yml [--GPU] [--Nt 96] [--scan tree|blocked] [--block k]
 *                [--reps 3] [--logdet] [--seed 1] [--csv bench.csv] [--label name]
 *                [--beta b] [--dump out.h5] [--field-scale s]
 *
 *  The lattice, beta and V come from the yml file as in autotune_RadialMCMC_PPP; --Nt overrides
 *  `system: Nt` and --beta `system: beta`. The field is a sample of the PPP gauge action, phi_t ~ N(0, delta V), drawn on the
 *  CPU from --seed, so every variant and device sees the same field. One untimed force call
 *  (cuBLAS/cuSOLVER start-up, exp(delta K), work buffers) comes first; then --reps timed calls,
 *  each between two device synchronizations.
 *
 *  Output: one log line and, with --csv, one appended CSV row with the timings, the peak memory
 *  (GPU: largest allocation of the caching allocator during the timed calls, if NSL was linked
 *  against c10_cuda; CPU: peak resident size of the process) and checksums of the force and of
 *  logdet, to compare variants and devices on the same field. A failure (e.g. out of memory) is
 *  written as a row with status "error: ..." and gives exit code 2. --dump writes phi, the force
 *  and logdet to an h5 file (datasets phi_re, phi_im, force_re, force_im, logdet, beta, Nt, ...).
 */

#include <chrono>
#include <filesystem>
#include <fstream>
#include <sys/resource.h>

#include <torch/cuda.h>
#include "NSL.hpp"

#ifdef NSL_HAVE_C10_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#endif

namespace {

typedef NSL::complex<double> Type;

struct Options {
    std::string file;
    bool gpu = false;
    NSL::size_t Nt = 0;
    std::string scan = "blocked";
    NSL::size_t block = 0;
    int reps = 3;
    bool logdet = false;
    int seed = 1;
    std::string csv;
    std::string label;
    double beta = 0.;
    std::string dump;
    double fieldScale = 1.;
};

//! real and imaginary parts of a 2D complex tensor as nested vectors (for HighFive)
std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>> toVectors(const NSL::Tensor<Type> & t){
    torch::Tensor c = torch::Tensor(t).to(torch::kCPU).contiguous();
    torch::Tensor re = torch::real(c).contiguous(), im = torch::imag(c).contiguous();
    std::vector<std::vector<double>> R(c.size(0), std::vector<double>(c.size(1))), I = R;
    auto a = re.accessor<double,2>(), b = im.accessor<double,2>();
    for (int64_t i = 0; i < c.size(0); ++i){
        for (int64_t j = 0; j < c.size(1); ++j){ R[i][j] = a[i][j]; I[i][j] = b[i][j]; }
    }
    return {R, I};
}

void synchronize(bool gpu){
    if (gpu) { torch::cuda::synchronize(); }
}

void resetPeakMemory(bool gpu){
#ifdef NSL_HAVE_C10_CUDA
    if (gpu) { c10::cuda::CUDACachingAllocator::resetPeakStats(c10::cuda::current_device()); }
#endif
}

//! peak memory in GB: GPU caching allocator since the last reset (-1 if unavailable), or the process peak RSS
double peakMemoryGB(bool gpu){
    if (gpu) {
#ifdef NSL_HAVE_C10_CUDA
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(c10::cuda::current_device());
        return double(stats.allocated_bytes[0].peak) / 1e9;   // [0]: aggregate over pools
#else
        return -1.;
#endif
    }
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return double(usage.ru_maxrss) / 1e9;   // bytes
#else
    return double(usage.ru_maxrss) / 1e6;   // kilobytes
#endif
}

struct Result {
    std::string status = "ok";
    NSL::size_t Nx = 0, Nt = 0, k = 0;
    double beta = 0.;
    double forceMean = -1., forceMin = -1., logdetMean = -1., peakGB = -1.;
    double forceSumRe = 0., forceAbsSum = 0.;
    Type logdet = 0.;
};

void writeCSV(const Options & opt, const Result & r){
    if (opt.csv.empty()) { return; }
    const bool header = !std::filesystem::exists(opt.csv);
    std::ofstream out(opt.csv, std::ios::app);
    if (header) {
        out << "label,file,Nx,Nt,beta,device,threads,scan,block_size,reps,force_mean_s,force_min_s,"
               "logdet_mean_s,peak_mem_GB,force_sum_re,force_abs_sum,logdet_re,logdet_im,seed,status\n";
    }
    std::string status = r.status;
    std::replace(status.begin(), status.end(), ',', ';');
    std::replace(status.begin(), status.end(), '\n', ' ');
    out << fmt::format("{},{},{},{},{},{},{},{},{},{},{:.6g},{:.6g},{:.6g},{:.4g},{:.17g},{:.17g},{:.17g},{:.17g},{},\"{}\"\n",
        opt.label, opt.file, r.Nx, r.Nt, r.beta, opt.gpu ? "GPU" : "CPU", torch::get_num_threads(),
        opt.scan, r.k, opt.reps, r.forceMean, r.forceMin, r.logdetMean, r.peakGB,
        r.forceSumRe, r.forceAbsSum, double(r.logdet.real()), double(r.logdet.imag()), opt.seed, status.substr(0, 200));
}

//! fills r as it goes, so that a failed run (e.g. out of memory) still reports Nx, Nt and beta
void run(const Options & opt, Result & r){
    YAML::Node yml = YAML::LoadFile(opt.file);
    NSL::Parameter params;
    params["beta"] = opt.beta > 0 ? opt.beta : yml["system"]["beta"].as<double>();
    params["Nt"]   = opt.Nt > 0 ? opt.Nt : yml["system"]["Nt"].as<NSL::size_t>();
    params["mu"]   = 0.;
    params["U"]    = yml["system"]["U"].as<double>();
    params["device"] = NSL::Device("CPU");
    r.Nt = params["Nt"].to<NSL::size_t>();
    r.beta = params["beta"].to<double>();

    NSL::Lattice::Generic<Type> lattice(yml);
    r.Nx = lattice.sites();

    // the field: phi_t ~ N(0, delta V) on the CPU, the same for every device and variant
    const NSL::Tensor<double> V = NSL::PPP::interactionMatrixFromYAML(yml);
    NSL::Action::PPPGaugeAction<Type> S_gauge(V, params);
    torch::manual_seed(opt.seed);
    NSL::Tensor<Type> phi(r.Nt, r.Nx);
    S_gauge.sample(phi);
    if (opt.fieldScale != 1.) { phi *= Type(opt.fieldScale); }

    const NSL::Device device = opt.gpu ? NSL::Device("GPU") : NSL::Device("CPU");
    lattice.to(device);
    params["device"] = device;
    NSL::FermionMatrix::HubbardExp<Type, decltype(lattice)> hfm(lattice, params);
    hfm.forceScan = opt.scan;
    hfm.blockSize = opt.block;
    r.k = (opt.scan == "blocked") ? hfm.effectiveBlockSize() : 0;
    hfm.populate(phi.to(device), NSL::Hubbard::Species::Particle);

    NSL::Logger::info("bench_PPP: {} sites, Nt = {}, beta = {}, {}, scan = {}{}", r.Nx, r.Nt, r.beta,
        opt.gpu ? "GPU" : "CPU", opt.scan, opt.scan == "blocked" ? fmt::format(" (k = {})", r.k) : "");

    // untimed warm-up
    hfm.gradLogDetM();
    synchronize(opt.gpu);
    resetPeakMemory(opt.gpu);

    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    NSL::Tensor<Type> force;
    for (int rep = 0; rep < opt.reps; ++rep) {
        synchronize(opt.gpu);
        const auto t0 = clock::now();
        force = NSL::Tensor<Type>(hfm.gradLogDetM(), true);
        synchronize(opt.gpu);
        times.push_back(std::chrono::duration<double>(clock::now() - t0).count());
    }
    r.forceMean = std::accumulate(times.begin(), times.end(), 0.) / times.size();
    r.forceMin  = *std::min_element(times.begin(), times.end());
    const NSL::Tensor<Type> forceCPU = force.to(NSL::Device("CPU"));
    r.forceSumRe  = torch::real(torch::Tensor(forceCPU)).sum().item<double>();
    r.forceAbsSum = torch::abs(torch::Tensor(forceCPU)).sum().item<double>();

    if (opt.logdet) {
        std::vector<double> ltimes;
        for (int rep = 0; rep < opt.reps; ++rep) {
            synchronize(opt.gpu);
            const auto t0 = clock::now();
            r.logdet = hfm.logDetM();
            synchronize(opt.gpu);
            ltimes.push_back(std::chrono::duration<double>(clock::now() - t0).count());
        }
        r.logdetMean = std::accumulate(ltimes.begin(), ltimes.end(), 0.) / ltimes.size();
    }
    r.peakGB = peakMemoryGB(opt.gpu);

    if (!opt.dump.empty()) {
        // the field, the force and logdet, e.g. for a high-precision reference
        HighFive::File f(opt.dump, HighFive::File::Overwrite);
        auto [phiRe, phiIm] = toVectors(phi);
        auto [fRe, fIm] = toVectors(forceCPU);
        f.createDataSet("phi_re", phiRe);
        f.createDataSet("phi_im", phiIm);
        f.createDataSet("force_re", fRe);
        f.createDataSet("force_im", fIm);
        f.createDataSet("logdet", std::vector<double>{double(r.logdet.real()), double(r.logdet.imag())});
        f.createDataSet("beta", r.beta);
        f.createDataSet("Nt", NSL::size_t(r.Nt));
        f.createDataSet("scan", opt.scan);
        f.createDataSet("block_size", NSL::size_t(r.k));
    }

    NSL::Logger::info("bench_PPP: force {:.4g} s (min {:.4g} s), logdet {:.4g} s, peak memory {:.3g} GB",
        r.forceMean, r.forceMin, r.logdetMean, r.peakGB);
    NSL::Logger::info("bench_PPP: checksums: sum Re force = {:.15g}, sum |force| = {:.15g}, logdet = {}",
        r.forceSumRe, r.forceAbsSum, NSL::to_string(r.logdet));
}

} // namespace

int main(int argc, char* argv[]){
    torch::InferenceMode guard;
    Options opt;
    CLI::App app{"bench_PPP: time and memory of the HubbardExp force"};
    std::string log_level, log_file;
    NSL::Logger::add_logger(app, log_level, log_file);
    app.add_option("-f,--file", opt.file, "yml file of the system (as for autotune_RadialMCMC_PPP)")->required();
    app.add_flag("--GPU", opt.gpu, "run on the GPU");
    app.add_option("--Nt", opt.Nt, "number of time slices (default: system: Nt)");
    app.add_option("--scan", opt.scan, "force scan: tree or blocked")->check(CLI::IsMember({"tree", "blocked"}));
    app.add_option("--block", opt.block, "block size for --scan blocked (0: default)");
    app.add_option("--reps", opt.reps, "number of timed force calls");
    app.add_flag("--logdet", opt.logdet, "also time logDetM");
    app.add_option("--seed", opt.seed, "seed of the field");
    app.add_option("--csv", opt.csv, "append a result row to this CSV file");
    app.add_option("--label", opt.label, "label written to the CSV row");
    app.add_option("--beta", opt.beta, "inverse temperature (default: system: beta)");
    app.add_option("--dump", opt.dump, "write phi, the force and logdet to this h5 file");
    app.add_option("--field-scale", opt.fieldScale, "multiply the sampled field by this factor (default 1)");
    CLI11_PARSE(app, argc, argv);
    NSL::Logger::init(log_level, log_file);

    Result r;
    int code = 0;
    try {
        run(opt, r);
    } catch (const std::exception & e) {
        r.status = std::string("error: ") + e.what();
        NSL::Logger::error("bench_PPP: {}", e.what());
        code = 2;
    }
    writeCSV(opt, r);
    return code;
}
