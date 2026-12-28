#ifndef NSL_FERMION_PROPAGATOR_TPP
#define NSL_FERMION_PROPAGATOR_TPP

#include "Configuration/Configuration.tpp"
#include "concepts.hpp"
#include "device.tpp"
#include "parameter.tpp"
#include "../measure.hpp"
#include "propagatorTools.tpp"

#include <functional>
#include <map>

namespace NSL::Measure::Hubbard {

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
class FermionPropagator: public Measurement {
    public:
        FermionPropagator(LatticeType & lattice, NSL::Parameter params, NSL::H5IO & h5, std::string basenode_):
            Measurement(params, h5),
            hfm_(lattice, params),
            // (Nt, Nx, Nx) only when a spatial component is computed (ensureCorr_); the projected
            // measurements (momentum, eigenbasis) never hold it
            corr_(
                params["device"].template to<NSL::Device>(),
                NSL::size_t(0),
                params["Nx"].template to<NSL::size_t>(),
                params["Nx"].template to<NSL::size_t>()
            ),
            phi_(
                params["device"].template to<NSL::Device>(),
                params["Nt"].template to<NSL::size_t>(),
                params["Nx"].template to<NSL::size_t>()
            ),
            basenode_(basenode_),
	expKdiag_(lattice.device(), lattice.sites()),
	Uk_(lattice.device(), lattice.sites(), lattice.sites()),
	Vk_(lattice.device(), lattice.sites(), lattice.sites()),
	PI_U_(storage_(params, lattice.sites())),
    PI_D_(lattice.device(),params["Nt"].template to<NSL::size_t>(),lattice.sites()),
    PI_V_(storage_(params, lattice.sites())),
    SIGMA_U_(storage_(params, lattice.sites())),
    SIGMA_D_(lattice.device(),params["Nt"].template to<NSL::size_t>(),lattice.sites()),
    SIGMA_V_(storage_(params, lattice.sites())),
	uu_(lattice.device(), lattice.sites(), lattice.sites()),
	dd_(lattice.device(), lattice.sites()),
	vv_(lattice.device(), lattice.sites(), lattice.sites()),
	vu_(lattice.device(), lattice.sites(), lattice.sites()),
	Qnew_(lattice.device(), lattice.sites(), lattice.sites()),
	Dnew_(lattice.device(), lattice.sites()),
	Vnew_(lattice.device(), lattice.sites(), lattice.sites())
    {
        PropagatorTools::configureAllocator();
    }

    FermionPropagator(LatticeType & lattice, NSL::Parameter params,NSL::H5IO & h5):
        FermionPropagator(
            lattice,
            params,
            h5, 
            params["name"]
        )
    {}

    /*! Position-space propagators of the free theory (phi = 0) and of all stored
     *  configurations with ID >= startConfig. For each source time s and species
     *  (particle, hole), with <base> = markovChain/<cfgID> or NonInteracting (s = 0 only):
     *    <basenode>/<base>/propagator/spatial/<species>/invM[t,<s>]   column, (Nt, Nx, Nx)
     *    <basenode>/<base>/propagator/spatial/<species>/invM[<s>,t]   row,    (Nt, Nx, Nx)
     *    <basenode>/<base>/propagator/spatial/<species>/invM[t,t]     diagonal (written for s = 0)
     *  Existing components are kept unless params["overwrite"] is true.
     */
    void measure(NSL::size_t startConfig);
    void measure() override { measure(NSL::size_t(0)); }
    //! Position-space propagators of the configuration in phi_ (phi_ = 0: free theory)
    void measure(NSL::size_t NumberTimeSources, NSL::size_t cfgID);

    /*! Momentum-projected propagators, same configurations and components as measure(),
     *  projected on the wall sources w = wallSources_() (each source of params["wallSources"]
     *  followed by its complex conjugate, indices 2k and 2k+1):
     *    <basenode>/<base>/propagator/momentum/<species>/invM[t,<s>]/<kSink>-<kSrc>   (Nt, bands, bands)
     *  and likewise invM[<s>,t] and invM[t,t], for all pairs (kSink, kSrc), with entry
     *  (t, sigmaSink, sigmaSrc) = <w(kSink, sigmaSink) | invM(t) | w(kSrc, sigmaSrc)>; and
     *    <basenode>/<base>/propagator/momentum/<species>/Q = 1/Nt sum_t Tr invM[t,t].
     *  The sources are recorded in <basenode>/Meta/propagator/momentum/wallSources (and
     *  params["momenta"], if given, in .../momenta). Both bases measure the same quantities.
     */
    void measureK(NSL::size_t startConfig = 0);
    //! Momentum-projected propagators of the configuration in phi_ (phi_ = 0: free theory)
    void measureK(NSL::size_t NumberTimeSources, NSL::size_t cfgID);

    /*! Propagators projected on eigenvectors of the hopping matrix, same configurations and
     *  components as measure(). The eigenvectors are selected by params["eigenvalueIndices"]
     *  (energy indices) or else by the Fermi window params["fermiWindowBelow"] (default 1) and
     *  params["fermiWindowAbove"] (default 0); see PropagatorTools::selectHoppingEigenbasis. They
     *  form one block of m bands, written as one dataset per component:
     *    <basenode>/<base>/propagator/eigenbasis/<species>/invM[t,<s>]   (Nt, m, m)
     *  with entry (t, i, j) = <v_i | invM(t) | v_j>, likewise invM[<s>,t] and invM[t,t], and
     *    <basenode>/<base>/propagator/eigenbasis/<species>/Q = 1/Nt sum_t Tr invM[t,t].
     *  Also, unprojected, the site-basis diagonal of the equal-time propagator,
     *    <basenode>/<base>/propagator/eigenbasis/<species>/diag(invM[t,t])   (Nt, Nx)
     *  with entry (t, x) = invM(t, t)_xx: the densities n = 1 - G_xx(t, t) that give the bridge-link
     *  weight 1/Lambda of the configuration (ppp_reduce.bridge_lambda) also when the window is partial.
     *  It is a separate component: a run on configurations measured before it was written adds it
     *  and keeps the rest.
     *  With params["dressed sources"] = true also the propagators whose source vectors carry the field
     *  of their own time slice, d_s(x) = phi(s, x) - mean_x phi(s, x), for every source time s:
     *    <basenode>/<base>/propagator/eigenbasis/particle/dressed/invM[t,<s>]   <v_i | invM(t, s) d_s | v_j>, (Nt, m, m)
     *    <basenode>/<base>/propagator/eigenbasis/particle/dressed/invM[<s>,t]   <v_i | d_s invM(s, t) | v_j>, (Nt, m, m)
     *    <basenode>/<base>/propagator/eigenbasis/particle/dressed/d[<s>]        <v_i | d_s | v_j>, (m, m)
     *  They give the correlators of operators whose electrons and holes see the potential at their own site
     *  (ppp_wickn.correlator_dressed). Particle species only (the hole propagators are the same numbers, see
     *  ppp_reduce.hole_relation_deviation), and not for the free theory, where d_s = 0. The propagators are
     *  computed once for both kinds: next to a new measurement the dressed ones cost two products with an
     *  (Nx, m) matrix per time slice; on configurations measured before only they are computed and added.
     *
     *  With params["all time sources"] = true also the propagators from EVERY time slice s to the sinks up to T_max
     *  slices later and earlier (particle species, not for the free theory), entry (s, T, i, j), T = 0 ... T_max:
     *    <basenode>/<base>/propagator/eigenbasis/particle/allTimeSources/invM[s+T,s]   <v_i | invM(s+T, s) | v_j>
     *    <basenode>/<base>/propagator/eigenbasis/particle/allTimeSources/invM[s,s+T]   <v_i | invM(s, s+T) | v_j>
     *  each (Nt, T_max+1, m, m), s+T taken mod Nt: the same numbers as invM[t,<s>] and invM[<s>,t]. With the dressed
     *  sources also, in allTimeSources/dressed/, the products named like their datasets, between <v_i| and |v_j>:
     *    invM[s+T,s]d[s]   d[s]invM[s,s+T]        the earlier time s dressed: a source at s, sinks later than it
     *    d[s+T]invM[s+T,s]   invM[s,s+T]d[s+T]    the later time s+T dressed: a source at s+T, sinks earlier than it
     *    d[s]                                     (Nt, m, m)
     *  They need only the stable equal-time propagators G(s,s) of all slices, i.e. one calcPiSigma(0) and
     *  measureDiagonal: G(s,s) and 1 - G(s,s) times the source vectors are carried to the other times by plain
     *  multiplication with the factors F(t) of the fermion matrix and their inverses (carry_). Rounding errors grow
     *  like e^{W tau}, W = the largest |eigenvalue| of the hopping matrix, hence the limited range:
     *  T_max = params["max tau"] (units of beta) or by default 24/W, i.e. 8/kappa on a honeycomb lattice, and at
     *  most Nt/2, which reaches every tau. The error at T_max is measured in every configuration and logged.
     *  A stored range that is shorter than the requested one is measured again.
     *  NumberTimeSources = 0 measures nothing but these, invM[t,t], diag(invM[t,t]) and Q, for the particles only:
     *  one pass instead of 2 (species) x NumberTimeSources with a column and a row each.
     *
     *  The selection and the vectors are recorded in <basenode>/Meta/propagator/eigenbasis and
     *  reused on later runs (PropagatorTools::recordEigenbasis).
     */
    void measureEigenbasis(NSL::size_t startConfig = 0);
    //! Eigenbasis projections of the configuration in phi_ (phi_ = 0: free theory)
    void measureEigenbasis(NSL::size_t NumberTimeSources, NSL::size_t cfgID);
    
    //! Spatial propagators of one configuration and species (see compute)
    struct Spatial {
        std::vector<NSL::size_t> sources;        //!< source times s
        std::vector<NSL::Tensor<Type>> column;   //!< invM[t, s] for every source, (Nt, Nx, Nx) each
        std::vector<NSL::Tensor<Type>> row;      //!< invM[s, t] for every source, (Nt, Nx, Nx) each
        NSL::Tensor<Type> diagonal;              //!< invM[t, t], (Nt, Nx, Nx)
    };

    /*! The spatial propagators of the field phi (Nt, Nx) and one species, computed in memory: nothing is read
     *  from or written to the h5 file. Same components, layout and arithmetic as measure() (the datasets
     *  invM[t,<s>], invM[<s>,t] and invM[t,t]), for the source times in `sources`; the diagonal uses the
     *  products of source time 0, as in measure(). For measurements on the fly.
     */
    Spatial compute(const NSL::Tensor<Type> & phi, NSL::Hubbard::Species species, const std::vector<NSL::size_t> & sources);

    //! The source times of measure() for NumberTimeSources sources: 0, step, 2 step, ... < Nt, step = ceil(Nt / NumberTimeSources)
    static std::vector<NSL::size_t> sourceTimes(NSL::size_t Nt, NSL::size_t NumberTimeSources){
        const NSL::size_t step = ceil((Nt+0.0)/NumberTimeSources);
        std::vector<NSL::size_t> out;
        for (NSL::size_t tsrc = 0; tsrc < Nt; tsrc += step) { out.push_back(tsrc); }
        return out;
    }

    //! Receives one time slice of a propagator component: sink(t, G) with G = invM[t, s] (column), invM[s, t] (row)
    //! or invM[t, t] (diagonal), (Nx, Nx) on the device. The slices arrive in the order of the computation.
    using Sink = std::function<void(NSL::size_t, const NSL::Tensor<Type> &)>;

    //! The components into corr_ (which must be (Nt, Nx, Nx): ensureCorr_)
    void measureDiagonal();
    void measureRow(NSL::size_t tsrc);
    void measureColumn(NSL::size_t tsrc);
    //! The components slice by slice into sink, without corr_
    void measureDiagonal(const Sink & sink);
    void measureRow(NSL::size_t tsrc, const Sink & sink);
    void measureColumn(NSL::size_t tsrc, const Sink & sink);

    void calcPiSigma(NSL::size_t tsrc);

    /*! Where the U and V factors of PI and SIGMA, (Nt, Nx, Nx) each, are kept: params["propagator storage"] =
     *  "device" (default) or "host". With "host" they live in host memory (pinned for a CUDA device, so that the
     *  copies are fast and asynchronous) and the t > 0 blocks copy their slices to the device: the device then holds
     *  no (Nt, Nx, Nx) tensor at all in the projected measurements, at the price of copying 4 Nt Nx^2 numbers per
     *  component ((7,6)x3 at Nt = 288: 43 GB per chain on the host instead of the device). The results are the
     *  same.
     */
    static bool hostStorage_(NSL::Parameter & params){
        if (!params.contains("propagator storage")) { return false; }
        const std::string s = params["propagator storage"].template to<std::string>();
        if (s != "device" && s != "host") {
            throw std::invalid_argument(fmt::format("FermionPropagator: propagator storage must be device or host, not '{}'", s));
        }
        return s == "host";
    }

    //! One (Nt, Nx, Nx) buffer for the U or V factors of PI or SIGMA, where hostStorage_ says
    static NSL::Tensor<Type> storage_(NSL::Parameter & params, NSL::size_t Nx){
        const NSL::size_t Nt = params["Nt"].template to<NSL::size_t>();
        const NSL::Device device = params["device"].template to<NSL::Device>();
        if (!hostStorage_(params)) { return NSL::Tensor<Type>(device, Nt, Nx, Nx); }
        auto opts = torch::TensorOptions().dtype<Type>().device(torch::kCPU);
        if (device.device().device().is_cuda()) {
            try {
                return NSL::Tensor<Type>(torch::empty({int64_t(Nt), int64_t(Nx), int64_t(Nx)}, opts.pinned_memory(true)));
            } catch (const std::exception & e) {
                NSL::Logger::warn("FermionPropagator: pinned host memory not available ({}); using pageable memory", e.what());
            }
        }
        return NSL::Tensor<Type>(torch::empty({int64_t(Nt), int64_t(Nx), int64_t(Nx)}, opts));
    }

    //! x on the computation device: x itself if it is there already (device storage), else an asynchronous copy
    NSL::Tensor<Type> dev_(const NSL::Tensor<Type> & x){
        const torch::Tensor t = static_cast<torch::Tensor>(x);
        const torch::Device d = this->params_["device"].template to<NSL::Device>().device().device();
        if (t.device() == d) { return x; }
        return NSL::Tensor<Type>(t.to(d, /*non_blocking=*/true));
    }

    //! Writes the slice x (device) into slice t of a PI or SIGMA buffer (device or host)
    static void put_(NSL::Tensor<Type> & store, NSL::size_t t, const NSL::Tensor<Type> & x){
        static_cast<torch::Tensor>(store).select(0, int64_t(t)).copy_(static_cast<torch::Tensor>(x), /*non_blocking=*/true);
    }

    //! corr_ with its full shape (Nt, Nx, Nx), for the spatial components
    void ensureCorr_(){
        const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
        const NSL::size_t Nx = this->params_["Nx"].template to<NSL::size_t>();
        torch::Tensor c = static_cast<torch::Tensor>(corr_);   // the same TensorImpl as corr_
        if (c.size(0) != int64_t(Nt)) { c.resize_({int64_t(Nt), int64_t(Nx), int64_t(Nx)}); }
    }

    // maybe make these private later. . .
    NSL::Tensor<Type> expKdiag_, Uk_, Vk_;
    NSL::Tensor<Type> PI_U_; //(device,Nt,Nx,Nx); // stores U of M = U.D.V [ = Q.D.(D^{-1}.R) ]
    NSL::Tensor<Type> PI_D_; //(device,Nt,Nx);    // stores D of M = U.D.V
    NSL::Tensor<Type> PI_V_; //(device,Nt,Nx,Nx); // stores V of M = U.D.V
    NSL::Tensor<Type> SIGMA_U_; //(device,Nt,Nx,Nx); // stores U of M = U.D.V [ = Q.D.(D^{-1}.R) ]
    NSL::Tensor<Type> SIGMA_D_; //(device,Nt,Nx);    // stores D of M = U.D.V
    NSL::Tensor<Type> SIGMA_V_; //(device,Nt,Nx,Nx); // stores V of M = U.D.V
    NSL::Tensor<Type> uu_; //(device, Nx, Nx);
    NSL::Tensor<Type> dd_; //(device, Nx);
    NSL::Tensor<Type> vv_; //(device, Nx, Nx);
    NSL::Tensor<Type> vu_; //(device, Nx, Nx);
    NSL::Tensor<Type> Qnew_; //(device, Nx, Nx);
    NSL::Tensor<Type> Dnew_; //(device, Nx);
    NSL::Tensor<Type> Vnew_; //(device, Nx, Nx);
    // The t > 0 parts of measureColumn/Row/Diagonal are independent per time slice: they run over blocks of
    // timeChunk_() slices with temporaries of that size. Since 2026-12-20 the projected measurements (momentum,
    // eigenbasis) take the slices one by one (Sink) and never hold corr_, and calcPiSigma builds PI and SIGMA slice
    // by slice: on the device only the four U, V buffers of PI and SIGMA are (Nt, Nx, Nx) (none with
    // params["propagator storage"] = "host"), against 5 tensors plus a full-size temporary before.

    /*! Time slices per block in the t > 0 parts: params["time chunk"] if given (>= 1), otherwise as many as keep
     *  one (block, Nx, Nx) temporary at or below 512 MiB (all Nt - 1 slices at once for small lattices).
     */
    NSL::size_t timeChunk_(){
        const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
        const NSL::size_t Nx = this->params_["Nx"].template to<NSL::size_t>();
        const NSL::size_t all = Nt > 1 ? Nt - 1 : 1;
        if (this->params_.contains("time chunk")) {
            const NSL::size_t c = this->params_["time chunk"].template to<NSL::size_t>();
            if (c < 1) { throw std::invalid_argument("FermionPropagator: time chunk must be >= 1"); }
            return std::min(c, all);
        }
        const double perSlice = double(Nx) * double(Nx) * double(sizeof(Type));
        return std::clamp<NSL::size_t>(NSL::size_t(512.0 * 1024 * 1024 / perSlice), 1, all);
    }

    //! The UDT (QR) or SVD factorisation of a batch, by hfm_.stabilityMethod
    std::tuple<NSL::Tensor<Type>,NSL::Tensor<Type>,NSL::Tensor<Type>> factor_(const NSL::Tensor<Type> & x){
        if (!this->hfm_.stabilityMethod.compare("SVD")) { return NSL::LinAlg::svd(x); }
        return PropagatorTools::udt(x);
    }

    FermionMatrixType hfm_;
    NSL::Hubbard::Species species_;

    protected:
    //! Name of the current species in the HDF5 layout
    std::string speciesName_() const {
        return species_ == NSL::Hubbard::Particle ? "particle" : "hole";
    }

    //! Node, relative to basenode_, of one component: <base>/propagator/<block>/<species>/<component>
    std::string node_(const std::string & block, bool free, NSL::size_t cfgID, const std::string & component) const {
        const std::string base = free ? std::string("/NonInteracting") : fmt::format("/markovChain/{}", cfgID);
        return fmt::format("{}/propagator/{}/{}/{}", base, block, speciesName_(), component);
    }

    //! true if the node exists and is kept; with params["overwrite"] an existing node is
    //! deleted (and false returned) so that it is computed and written again. An incomplete node
    //! (PropagatorTools::complete; `leaves` datasets expected in a group, 0: any number) is
    //! deleted and measured again as well.
    bool skip_(const std::string & node, std::size_t leaves = 0){
        const std::string full = std::string(basenode_) + node;
        if (!this->h5_.exist(full)) { return false; }
        if (this->params_["overwrite"].template to<bool>()) {
            this->h5_.deleteData(full);
            return false;
        }
        if (!PropagatorTools::complete(this->h5_.getFile(), full, leaves)) {
            NSL::Logger::warn("{} is incomplete (an interrupted write?): measured again", full);
            this->h5_.deleteData(full);
            return false;
        }
        return true;
    }

    //! Writes the site-basis diagonal of invM[t,t], diag (Nt, Nx), at node; nothing if it has a non-finite entry
    void writeSiteDiagonal_(const torch::Tensor & diag, const std::string & node){
        NSL::Stop::WriteGuard writing;
        NSL::Tensor<Type> out(diag.contiguous());
        PropagatorTools::requireFinite(out, std::string(basenode_) + node);
        this->h5_.write(out, std::string(basenode_) + node);
    }

    //! The wall sources of the momentum projection: each source of params["wallSources"]
    //! (shape blocks x bands x Nx) followed by its complex conjugate (indices 2k and 2k+1)
    NSL::Tensor<Type> wallSources_(){
        NSL::Tensor<Type> src(params_["wallSources"]);
        NSL::Tensor<Type> w(params_["device"].template to<NSL::Device>(), 2 * src.shape(0), src.shape(1), src.shape(2));
        w(NSL::Slice(0, NSL::none_t(), 2), NSL::Ellipsis()) = src;
        w(NSL::Slice(1, NSL::none_t(), 2), NSL::Ellipsis()) = NSL::LinAlg::conj(src);
        return w;
    }

    //! Writes the projections P (PropagatorTools::projectAll, slice by slice) of one component: for the
    //! momentum block one dataset per pair, node/<kSink>-<kSrc> of shape (Nt, bands, bands); for
    //! the eigenbasis (a single block) one dataset (Nt, m, m) at node. Nothing is written if P
    //! has a non-finite entry.
    void writeProjected_(const torch::Tensor & P, const std::string & block, const std::string & node){
        using torch::indexing::Slice;
        // a SIGTERM waits until all leaves of the component are written (NSL::Stop)
        NSL::Stop::WriteGuard writing;
        PropagatorTools::requireFinite(P, std::string(basenode_) + node);
        if (block == "eigenbasis") {
            NSL::Tensor<Type> out(P.index({Slice(), 0, Slice(), 0, Slice()}).contiguous());
            this->h5_.write(out, std::string(basenode_) + node);
            return;
        }
        for (int64_t kSrc = 0; kSrc < P.size(3); ++kSrc) {
            for (int64_t kSink = 0; kSink < P.size(1); ++kSink) {
                NSL::Tensor<Type> out(P.index({Slice(), kSink, Slice(), kSrc, Slice()}).contiguous());
                this->h5_.write(out, std::string(basenode_) + node + fmt::format("/{}-{}", kSink, kSrc));
            }
        }
    }

    //! params["all time sources"] (measureEigenbasis)
    bool allTimeSources_(){
        return this->params_.contains("all time sources") && this->params_["all time sources"].template to<bool>();
    }

    //! T_max of the all-slice propagators in time slices (measureEigenbasis); determined once
    int64_t allTimeSourcesRange_(){
        if (allRange_ > 0) { return allRange_; }
        const int64_t Nt = this->params_["Nt"].template to<NSL::size_t>();
        const double delta = this->params_["beta"].template to<double>() / double(Nt);
        const torch::Tensor K = static_cast<torch::Tensor>(hfm_.Lat.hopping_matrix());
        const double W = torch::linalg_eigvalsh(K, "L").abs().max().template item<double>();
        double maxTau = W > 0 ? 24. / W : delta * Nt;
        if (this->params_.contains("max tau")) { maxTau = this->params_["max tau"].template to<double>(); }
        const double slices = maxTau / delta + 1e-6;
        if (!(slices >= 1)) {
            throw std::invalid_argument(fmt::format("FermionPropagator: max tau = {} is shorter than one time slice ({})", maxTau, delta));
        }
        allRange_ = std::max<int64_t>(1, std::min<int64_t>(Nt / 2, slices >= double(Nt) ? Nt : int64_t(slices)));
        NSL::Logger::info("Every time slice as a source: sinks up to {} time slices (tau = {:.4g}) away; rounding errors grow like e^(W tau), W tau = {:.3g}",
            allRange_, allRange_ * delta, W * allRange_ * delta);
        return allRange_;
    }
    int64_t allRange_ = 0;
    double carryError_ = 0;      //!< the largest rounding error at T_max so far (carry_)

    //! skip_ for an all-slice component, (Nt, T_max+1, ...): a stored range shorter than T is measured again
    bool skipRange_(const std::string & node, int64_t T){
        const std::string full = std::string(basenode_) + node;
        if (this->h5_.exist(full) && PropagatorTools::complete(this->h5_.getFile(), full)) {
            std::vector<NSL::size_t> shape;
            this->h5_.getFile().getDataSet(full).getAttribute("shape").read(shape);
            if (shape.size() == 4 && int64_t(shape[1]) < T + 1) {
                NSL::Logger::info("{} reaches only {} time slices: measured again up to {}", full, shape[1] - 1, T);
                this->h5_.deleteData(full);
                return false;
            }
        }
        return skip_(node);
    }

    //! The all-slice components, named as in <species>/allTimeSources/ (measureEigenbasis)
    static std::vector<std::string> allTimesNames_(bool dressed){
        std::vector<std::string> names = {"invM[s+T,s]", "invM[s,s+T]"};
        if (dressed) {
            for (const char * n: {"invM[s+T,s]d[s]", "d[s]invM[s,s+T]", "d[s+T]invM[s+T,s]", "invM[s,s+T]d[s+T]", "d[s]"}) {
                names.push_back(std::string("dressed/") + n);
            }
        }
        return names;
    }

    /*! The propagators from every time slice s to the sinks T = 0 ... Tmax slices later and earlier, from the equal-time
     *  ones G = invM[s,s]: all components of allTimesNames_, entries (s, T, i, j). V (Nx, m) are the vectors v_j, d (Nx, Nt)
     *  the field d_s(x) of the dressed vectors (undefined: none). With S(s) = V, or [V, d_s V], n = m or 2m columns,
     *     x(:, s, :) = G S(s),    y(:, s, :) = G^T S'(s), S' = S with conj(V) for V,    both (Nx, Nt, n).
     *  They are multiplied with F(t) = e^{sgn delta K} diag(phiExp(t)) e^{sgn mu}, for all s at once:
     *     invM[s+T, s] =  F(s+T-1) ... F(s) invM[s,s],    invM[s, s+T] = -(1 - invM[s,s]) F(s)^-1 ... F(s+T-1)^-1,
     *  with another factor -1 once s+T passes the time boundary (antiperiodic).
     *  hfm_ must be populated with phi_. Records the rounding error at Tmax and warns above 1e-5: the difference between
     *  the forward propagator and the same one carried from the sink, invM[t, t-T] = invM[t,t] F(t-1) ... F(t-T).
     */
    std::map<std::string, torch::Tensor> carry_(torch::Tensor x, torch::Tensor y, const torch::Tensor & V, const torch::Tensor & d, int64_t Tmax){
        const int64_t Nx = x.size(0), Nt = x.size(1), m = V.size(1);
        const bool dressed = d.defined();
        const torch::Tensor A = static_cast<torch::Tensor>(hfm_.Lat.exp_hopping_matrix(hfm_.sgn_ * hfm_.delta_));
        const torch::Tensor Ait = static_cast<torch::Tensor>(hfm_.Lat.exp_hopping_matrix(-hfm_.sgn_ * hfm_.delta_)).transpose(0, 1);
        const torch::Tensor p = static_cast<torch::Tensor>(NSL::Tensor<Type>(hfm_.phiExp_ * NSL::LinAlg::exp(hfm_.sgn_ * hfm_.mu_))).transpose(0, 1);   // (Nx, Nt)
        const torch::Tensor pi = p.reciprocal();
        const torch::Tensor Vt = V.transpose(0, 1).contiguous(), Vh = Vt.conj().resolve_conj(), Vc = Vh.transpose(0, 1);
        auto times = [&](const torch::Tensor & M, const torch::Tensor & z){      // M on the site index of z (Nx, Nt, k)
            return torch::mm(M, z.reshape({Nx, Nt * z.size(2)})).reshape({M.size(0), Nt, z.size(2)});
        };
        auto at = [&](const torch::Tensor & q, int64_t shift){                    // q(:, s + shift) for all s
            return torch::roll(q, {-shift}, {1}).unsqueeze(-1);
        };
        auto plain = [&](const torch::Tensor & z){ return z.slice(2, 0, m); };

        std::map<std::string, torch::Tensor> out;
        for (const std::string & name: allTimesNames_(dressed)) {
            if (name != "dressed/d[s]") { out[name] = torch::empty({Nt, Tmax + 1, m, m}, x.options()); }
        }
        auto store = [&](int64_t T){
            auto put = [&](const std::string & name, const torch::Tensor & value){ out.at(name).select(1, T).copy_(value); };
            const torch::Tensor f = times(Vh, x).permute({1, 0, 2}), b = times(Vt, y).permute({1, 2, 0});   // (Nt, m, n), (Nt, n, m)
            put("invM[s+T,s]", f.slice(2, 0, m));
            put("invM[s,s+T]", b.slice(1, 0, m));
            if (!dressed) { return; }
            put("dressed/invM[s+T,s]d[s]", f.slice(2, m, 2 * m));
            put("dressed/d[s]invM[s,s+T]", b.slice(1, m, 2 * m));
            put("dressed/d[s+T]invM[s+T,s]", times(Vh, at(d, T) * plain(x)).permute({1, 0, 2}));
            put("dressed/invM[s,s+T]d[s+T]", times(Vt, at(d, T) * plain(y)).permute({1, 2, 0}));
        };
        torch::Tensor z = plain(y).clone();                                       // (V^+ invM[t,t])^T, for the check
        store(0);
        plain(y) -= Vc.unsqueeze(1);                                              // -(1 - G)^T S'
        if (dressed) { y.slice(2, m, 2 * m) -= d.unsqueeze(-1) * Vc.unsqueeze(1); }
        for (int64_t T = 1; T <= Tmax; ++T) {
            x = times(A, at(p, T - 1) * x);
            y = times(Ait, at(pi, T - 1) * y);
            x.select(1, Nt - T).neg_();                                           // s + T = Nt: over the time boundary
            y.select(1, Nt - T).neg_();
            store(T);
            z = at(p, -T) * times(A.transpose(0, 1), z);                          // invM[t, t-T], t = 0 ... Nt-1
            z.select(1, T - 1).neg_();                                            // t - T = -1: over the time boundary
        }
        if (dressed) {
            out["dressed/d[s]"] = times(Vh, d.unsqueeze(-1) * V.unsqueeze(1)).permute({1, 0, 2});
        }

        // <v_i | invM[s+T, s] | v_j> at Tmax from both sides, s = t - T; relative to the largest equal-time element
        const torch::Tensor & F = out.at("invM[s+T,s]");
        const torch::Tensor other = torch::roll(times(Vt, z).permute({1, 2, 0}), {-Tmax}, {0});
        const double size = std::max(1., F.select(1, 0).abs().max().template item<double>());
        const double error = (F.select(1, Tmax) - other).abs().max().template item<double>() / size;
        carryError_ = std::max(carryError_, error);
        if (!(error < 1e-5)) {
            NSL::Logger::warn("Every time slice as a source: rounding error {:.1e} at {} time slices; use a smaller maxTau", error, Tmax);
        }
        return out;
    }

    //! Writes an all-slice component x at node; nothing if it has a non-finite entry
    void writeAllTimes_(const torch::Tensor & x, const std::string & node){
        NSL::Stop::WriteGuard writing;
        NSL::Tensor<Type> out(x.contiguous());
        PropagatorTools::requireFinite(out, std::string(basenode_) + node);
        this->h5_.write(out, std::string(basenode_) + node);
    }

    //! Projected propagators (block "momentum" or "eigenbasis") of the configuration in phi_
    void measureProjected_(const std::string & block, NSL::Tensor<Type> & w, NSL::size_t NumberTimeSources, NSL::size_t cfgID);

    //! Selects (or reuses) the hopping eigenvectors and sets eigSources_; runs once
    void setupEigenbasis_(){
        if (eigenbasisReady_) { return; }
        PropagatorTools::EigenbasisRequest req;
        if (this->params_.contains("eigenvalueIndices")) {
            const torch::Tensor idx = static_cast<torch::Tensor>(NSL::Tensor<double>(this->params_["eigenvalueIndices"])).to(torch::kCPU).to(torch::kLong).contiguous();
            req.energyIndices = std::vector<int64_t>(idx.data_ptr<int64_t>(), idx.data_ptr<int64_t>() + idx.numel());
        }
        if (this->params_.contains("fermiWindowBelow")) { req.below = this->params_["fermiWindowBelow"].template to<int>(); }
        if (this->params_.contains("fermiWindowAbove")) { req.above = this->params_["fermiWindowAbove"].template to<int>(); }
        // the real part of mu shifts the single-particle energies eps = -(lambda + mu); an imaginary part does not
        const double mu = this->params_.contains("mu") ? this->params_["mu"].template to<NSL::complex<double>>().real() : 0.;
        const torch::Tensor K = static_cast<torch::Tensor>(hfm_.Lat.hopping_matrix());
        const PropagatorTools::EigenbasisSelection sel = PropagatorTools::selectHoppingEigenbasis(K, mu, req);
        const torch::Tensor V = PropagatorTools::recordEigenbasis<Type>(
            this->h5_, std::string(basenode_) + "/Meta/propagator/eigenbasis", sel, this->params_["overwrite"].template to<bool>());
        // one block whose m bands are the selected vectors: (1, m, Nx)
        const NSL::Device device = this->params_["device"].template to<NSL::Device>();
        eigSources_ = NSL::Tensor<Type>(V.transpose(0, 1).unsqueeze(0).contiguous().to(device.device().device()));
        eigenbasisReady_ = true;
    }

    //! The selected hopping eigenvectors as the m bands of one block, (1, m, Nx)
    NSL::Tensor<Type> eigSources_;
    bool eigenbasisReady_ = false;

    //! Writes value to node (relative to basenode_) or checks that the stored value is the
    //! same; a different stored value is replaced with params["overwrite"], otherwise an error
    template<NSL::Concept::isNumber T>
    void recordOrCheck_(NSL::Tensor<T> & value, const std::string & node){
        const std::string full = std::string(basenode_) + node;
        if (this->h5_.exist(full)) {
            NSL::Tensor<T> stored(value, true);
            this->h5_.read(stored, full);
            const torch::Tensor a = static_cast<torch::Tensor>(stored).cpu();
            const torch::Tensor b = static_cast<torch::Tensor>(value).cpu();
            if (a.sizes() == b.sizes() && torch::equal(a, b)) { return; }
            if (!this->params_["overwrite"].template to<bool>()) {
                throw std::runtime_error(fmt::format(
                    "{} differs from the value in the parameter file, so new momentum data would not match "
                    "the stored data. Use the same wall sources and momenta, another file, or --overwrite "
                    "to measure all momentum data again.", full));
            }
            this->h5_.deleteData(full);
        }
        this->h5_.write(value, full);
    }

    //! Records the wall sources used (and the momentum labels, if given) in Meta/propagator/momentum
    void writeMomentumMeta_(NSL::Tensor<Type> & w){
        recordOrCheck_(w, "/Meta/propagator/momentum/wallSources");
        if (this->params_.contains("momenta")) {
            NSL::Tensor<double> momenta = this->params_["momenta"];
            recordOrCheck_(momenta, "/Meta/propagator/momentum/momenta");
        }
    }

    //! Reads every stored configuration with ID >= startConfig into phi_ and calls f(cfgID); with params["every"] = N > 1
    //! only the IDs that are multiples of N (a fixed grid: reruns and startConfig do not shift it)
    template<typename Function>
    void forConfigurations_(NSL::size_t startConfig, Function f){
        auto [minCfg, maxCfg] = this->h5_.getMinMaxConfigs(std::string(basenode_) + "/markovChain");
        const NSL::size_t firstCfg = std::max<NSL::size_t>(minCfg, startConfig);
        const NSL::size_t every = this->params_.contains("every") ? this->params_["every"].template to<NSL::size_t>() : 1;
        if (every < 1) { throw std::runtime_error("measurements: every must be a positive integer"); }
        if (every == 1) {
            NSL::Logger::info("Found configurations {} to {}; measuring from {}", minCfg, maxCfg, firstCfg);
        } else {
            NSL::Logger::info("Found configurations {} to {}; measuring the multiples of {} from {}", minCfg, maxCfg, every, firstCfg);
        }
        for (NSL::size_t cfgID = firstCfg; cfgID <= NSL::size_t(maxCfg); ++cfgID) {
            if (cfgID % every) { continue; }
            // configuration IDs need not be contiguous; a missing field would otherwise leave the
            // previous phi_ in place and write its propagators under this ID
            const std::string phiNode = fmt::format("{}/markovChain/{}/phi", std::string(basenode_), cfgID);
            if (!this->h5_.exist(phiNode)) { continue; }
            // safe early stop (NSL::Stop): every component written so far is complete
            if (NSL::Stop::requested()) {
                NSL::Logger::warn("Measurement stopped ({}) before configuration {}. Run again to continue.",
                    NSL::Stop::signalName(), cfgID);
                break;
            }
            NSL::Logger::info("Measuring configuration {}/{}", cfgID, maxCfg);
            this->h5_.read(phi_, phiNode);
            f(cfgID);
        }
    }

    NSL::Tensor<Type> corr_;
    NSL::Tensor<Type> phi_;

    std::string basenode_;
};

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measure(NSL::size_t NumberTimeSources, NSL::size_t cfgID){
    const bool free = (phi_ == Type(0)).all();
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
    const NSL::size_t tsrcStep = ceil((Nt+0.0)/NumberTimeSources);
    NSL::size_t kept = 0;

    ensureCorr_();
    corr_ = Type(0);
    for (const NSL::Hubbard::Species species: {NSL::Hubbard::Particle, NSL::Hubbard::Hole}) {
        species_ = species;
        for (NSL::size_t tsrc = 0; tsrc < Nt; tsrc += tsrcStep) {
            // the fermion matrix and the prefix/suffix products of this source time are
            // computed once, and only if a component has to be measured
            bool ready = false;
            auto component = [&](const std::string & name, auto && compute){
                const std::string node = node_("spatial", free, cfgID, name);
                if (skip_(node)) { ++kept; return; }
                if (NSL::Stop::requested()) { return; }
                if (!ready) {
                    hfm_.populate(phi_, species_);
                    calcPiSigma(tsrc);
                    ready = true;
                }
                compute();
                PropagatorTools::requireFinite(corr_, std::string(basenode_) + node);
                this->h5_.write(corr_, std::string(basenode_) + node);
            };
            component(fmt::format("invM[t,{}]", tsrc), [&](){ measureColumn(tsrc); });
            component(fmt::format("invM[{},t]", tsrc), [&](){ measureRow(tsrc); });
            // the diagonal uses the prefix/suffix products of source time 0
            if (tsrc == 0) { component("invM[t,t]", [&](){ measureDiagonal(); }); }
        }
    }
    if (kept > 0) {
        NSL::Logger::info("{}: kept {} existing spatial component(s)", free ? std::string("free theory") : fmt::format("configuration {}", cfgID), kept);
    }
} // measure(Ntsrc, cfgID)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measure(NSL::size_t startConfig){
    NSL::Logger::info("Start measuring position-space propagators (Hubbard::FermionPropagator); time slices per block: {}; PI, SIGMA storage: {}", timeChunk_(), hostStorage_(this->params_) ? "host" : "device");

    // free theory: phi = 0, source time 0
    phi_ = Type(0);
    measure(1, 0);

    const NSL::size_t NumberTimeSources = this->params_["Number Time Sources"].template to<NSL::size_t>();
    forConfigurations_(startConfig, [&](NSL::size_t cfgID){ measure(NumberTimeSources, cfgID); });
} // measure(startConfig)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
typename FermionPropagator<Type,LatticeType,FermionMatrixType>::Spatial
FermionPropagator<Type,LatticeType,FermionMatrixType>::compute(const NSL::Tensor<Type> & phi, NSL::Hubbard::Species species, const std::vector<NSL::size_t> & sources){
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
    Spatial out;
    out.sources = sources;
    species_ = species;
    ensureCorr_();
    corr_ = Type(0);
    // the same sequence as measure(): per source time the fermion matrix and the prefix/suffix
    // products, then column, row and (source time 0) the diagonal; the results are deep copies of corr_
    bool haveDiagonal = false;
    for (const NSL::size_t tsrc: sources) {
        if (tsrc >= Nt) { throw std::invalid_argument(fmt::format("FermionPropagator::compute: source time {} >= Nt = {}", tsrc, Nt)); }
        hfm_.populate(phi, species_);
        calcPiSigma(tsrc);
        measureColumn(tsrc);
        out.column.push_back(NSL::Tensor<Type>(corr_, true));
        measureRow(tsrc);
        out.row.push_back(NSL::Tensor<Type>(corr_, true));
        if (tsrc == 0) {
            measureDiagonal();
            out.diagonal = NSL::Tensor<Type>(corr_, true);
            haveDiagonal = true;
        }
    }
    if (!haveDiagonal) {
        hfm_.populate(phi, species_);
        calcPiSigma(0);
        measureDiagonal();
        out.diagonal = NSL::Tensor<Type>(corr_, true);
    }
    return out;
} // compute(phi, species, sources)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureProjected_(const std::string & block, NSL::Tensor<Type> & w, NSL::size_t NumberTimeSources, NSL::size_t cfgID){
    const bool free = (phi_ == Type(0)).all();
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
    // every time slice as a source (measureEigenbasis); without time sources only these and the diagonal, particles only
    const bool allTimes = block == "eigenbasis" && !free && allTimeSources_();
    const bool columns = NumberTimeSources > 0;
    if (!columns && !(block == "eigenbasis" && allTimeSources_())) {
        throw std::invalid_argument("FermionPropagator: Number Time Sources = 0 needs the eigenbasis projection with all time sources");
    }
    if (!columns && free) { return; }          // a stored phi = 0: the free theory, measured with one source
    const NSL::size_t tsrcStep = columns ? NSL::size_t(ceil((Nt+0.0)/NumberTimeSources)) : Nt;
    const NSL::size_t Nx = this->params_["Nx"].template to<NSL::size_t>();
    NSL::size_t kept = 0;
    // a momentum component is a group with one dataset per (kSink, kSrc) pair of the wall sources w
    const std::size_t leaves = block == "momentum" ? std::size_t(w.shape(0) * w.shape(0)) : 0;
    // source vectors that carry the field of their time slice, next to the plain ones (measureEigenbasis)
    const bool dressedSources = block == "eigenbasis" && this->params_.contains("dressed sources")
        && this->params_["dressed sources"].template to<bool>();

    // the components arrive slice by slice (Sink) and are projected at once: corr_ is not used. projectOne(G)
    // is PropagatorTools::projectAll of the single slice G, (K, B, K, B).
    const torch::Tensor W = static_cast<torch::Tensor>(w);
    auto newP = [&](){ return torch::empty({int64_t(Nt), W.size(0), W.size(1), W.size(0), W.size(1)}, W.options()); };
    auto projectOne = [&](const NSL::Tensor<Type> & G){
        return PropagatorTools::projectAll(NSL::Tensor<Type>(static_cast<torch::Tensor>(G).unsqueeze(0)), w).select(0, 0);
    };
    for (const NSL::Hubbard::Species species: {NSL::Hubbard::Particle, NSL::Hubbard::Hole}) {
        if (!columns && species == NSL::Hubbard::Hole) { continue; }
        species_ = species;
        for (NSL::size_t tsrc = 0; tsrc < Nt; tsrc += tsrcStep) {
            // the fermion matrix and the prefix/suffix products of this source time are
            // computed once, and only if a component has to be measured
            bool ready = false;
            auto prepare = [&](){
                if (ready) { return; }
                hfm_.populate(phi_, species_);
                calcPiSigma(tsrc);
                ready = true;
            };
            // d_s(x) = phi(s, x) - mean_x phi(s, x) of the source slice, as the factor of the source index of
            // invM: its columns (1, Nx) in invM[t, s], its rows (Nx, 1) in invM[s, t]
            const bool dress = dressedSources && species == NSL::Hubbard::Particle && !free;
            torch::Tensor d;
            if (dress) {
                d = static_cast<torch::Tensor>(phi_).select(0, int64_t(tsrc));
                d = d - d.mean();
            }
            // one pass over the time slices fills the component and its version with the dressed source vectors
            auto component = [&](const std::string & name, const torch::Tensor & factor, auto && compute){
                const std::string node = node_(block, free, cfgID, name);
                const std::string nodeDressed = node_(block, free, cfgID, "dressed/" + name);
                const bool needP = !skip_(node, leaves), needX = dress && !skip_(nodeDressed);
                kept += !needP + (dress && !needX);
                if (!(needP || needX) || NSL::Stop::requested()) { return; }
                prepare();
                torch::Tensor P = needP ? newP() : torch::Tensor(), X = needX ? newP() : torch::Tensor();
                compute(Sink([&](NSL::size_t t, const NSL::Tensor<Type> & G){
                    if (needP) { P.select(0, int64_t(t)).copy_(projectOne(G)); }
                    if (needX) { X.select(0, int64_t(t)).copy_(projectOne(NSL::Tensor<Type>(static_cast<torch::Tensor>(G) * factor))); }
                }));
                if (needP) { writeProjected_(P, block, node); }
                if (needX) { writeProjected_(X, block, nodeDressed); }
            };
            if (columns) {
                component(fmt::format("invM[t,{}]", tsrc), dress ? d.unsqueeze(0) : d, [&](const Sink & sink){ measureColumn(tsrc, sink); });
                component(fmt::format("invM[{},t]", tsrc), dress ? d.unsqueeze(1) : d, [&](const Sink & sink){ measureRow(tsrc, sink); });
            }
            if (columns && dress) {
                const std::string nodeD = node_(block, free, cfgID, fmt::format("dressed/d[{}]", tsrc));
                if (skip_(nodeD)) { ++kept; }
                else if (!NSL::Stop::requested()) {
                    NSL::Stop::WriteGuard writing;
                    NSL::Tensor<Type> D(projectOne(NSL::Tensor<Type>(torch::diag(d))).select(2, 0).select(0, 0).contiguous());
                    this->h5_.write(D, std::string(basenode_) + nodeD);
                }
            }

            // the diagonal, and Q = 1/Nt sum_t Tr invM[t,t], use the products of source time 0; the eigenbasis
            // block also keeps the site-basis diagonal of invM[t,t] (the bridge-link weights)
            if (tsrc == 0) {
                const std::string nodeD = node_(block, free, cfgID, "invM[t,t]");
                const std::string nodeQ = node_(block, free, cfgID, "Q");
                const std::string nodeS = node_(block, free, cfgID, "diag(invM[t,t])");
                const bool site = block == "eigenbasis";
                const bool needD = !skip_(nodeD, leaves), needQ = !skip_(nodeQ), needS = site && !skip_(nodeS);
                kept += !needD + !needQ + (site && !needS);
                // every time slice as a source: the components that are missing (or have a shorter range)
                std::vector<std::string> missing;
                if (allTimes && species == NSL::Hubbard::Particle) {
                    for (const std::string & name: allTimesNames_(dress)) {
                        if (skipRange_(node_(block, free, cfgID, "allTimeSources/" + name), allTimeSourcesRange_())) { ++kept; }
                        else { missing.push_back(name); }
                    }
                }
                const bool slices = !missing.empty();
                if ((needD || needQ || needS || slices) && !NSL::Stop::requested()) {
                    prepare();
                    // invM[t,t] times the source vectors of every time slice (carry_): V, with dressing also d_t V
                    torch::Tensor V, ds, x, y;
                    if (slices) {
                        V = W.select(0, 0).transpose(0, 1).contiguous();                                   // (Nx, m)
                        if (dress) {
                            const torch::Tensor f = static_cast<torch::Tensor>(phi_);
                            ds = (f - f.mean(1, true)).transpose(0, 1).contiguous();                       // (Nx, Nt)
                        }
                        x = torch::empty({int64_t(Nx), int64_t(Nt), (dress ? 2 : 1) * V.size(1)}, W.options());
                        y = torch::empty_like(x);
                    }
                    torch::Tensor P = needD ? newP() : torch::Tensor();
                    torch::Tensor Sd = needS ? torch::empty({int64_t(Nt), int64_t(Nx)}, W.options()) : torch::Tensor();
                    Type Q = 0;
                    // the slices arrive in the order t = 0, 1, ..., Nt-1: Q sums in the same order as before
                    measureDiagonal(Sink([&](NSL::size_t t, const NSL::Tensor<Type> & G){
                        if (needD) { P.select(0, int64_t(t)).copy_(projectOne(G)); }
                        if (needS) { Sd.select(0, int64_t(t)).copy_(torch::diagonal(static_cast<torch::Tensor>(G), 0, -2, -1)); }
                        if (needQ) { Q += NSL::LinAlg::diag(G).sum(); }
                        if (slices) {
                            const torch::Tensor g = static_cast<torch::Tensor>(G);
                            torch::Tensor S = V;
                            torch::Tensor Sc = V.conj().resolve_conj();
                            if (dress) {
                                const torch::Tensor dt = ds.select(1, int64_t(t)).unsqueeze(1);
                                S = torch::cat({S, dt * S}, 1);
                                Sc = torch::cat({Sc, dt * Sc}, 1);
                            }
                            x.select(1, int64_t(t)).copy_(torch::mm(g, S));
                            y.select(1, int64_t(t)).copy_(torch::mm(g.transpose(0, 1), Sc));
                        }
                    }));
                    if (needD) { writeProjected_(P, block, nodeD); }
                    if (needS) { writeSiteDiagonal_(Sd, nodeS); }
                    if (needQ) {
                        Q /= Type(Nt);
                        PropagatorTools::requireFiniteScalar(Q, std::string(basenode_) + nodeQ);
                        this->h5_.write(Q, std::string(basenode_) + nodeQ);
                    }
                    if (slices) {
                        const std::map<std::string, torch::Tensor> all = carry_(x, y, V, ds, allTimeSourcesRange_());
                        for (const std::string & name: missing) {
                            writeAllTimes_(all.at(name), node_(block, free, cfgID, "allTimeSources/" + name));
                        }
                    }
                }
            }
        }
    }
    if (kept > 0) {
        NSL::Logger::info("{}: kept {} existing {} component(s)", free ? std::string("free theory") : fmt::format("configuration {}", cfgID), kept, block);
    }
} // measureProjected_(block, w, Ntsrc, cfgID)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureK(NSL::size_t NumberTimeSources, NSL::size_t cfgID){
    NSL::Tensor<Type> w = wallSources_();
    measureProjected_("momentum", w, NumberTimeSources, cfgID);
} // measureK(Ntsrc, cfgID)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureEigenbasis(NSL::size_t NumberTimeSources, NSL::size_t cfgID){
    setupEigenbasis_();
    measureProjected_("eigenbasis", eigSources_, NumberTimeSources, cfgID);
} // measureEigenbasis(Ntsrc, cfgID)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureEigenbasis(NSL::size_t startConfig){
    NSL::Logger::info("Start measuring hopping-eigenbasis projected propagators (Hubbard::FermionPropagator); time slices per block: {}; PI, SIGMA storage: {}", timeChunk_(), hostStorage_(this->params_) ? "host" : "device");
    setupEigenbasis_();

    // free theory: phi = 0, source time 0
    phi_ = Type(0);
    measureEigenbasis(1, 0);

    const NSL::size_t NumberTimeSources = this->params_["Number Time Sources"].template to<NSL::size_t>();
    forConfigurations_(startConfig, [&](NSL::size_t cfgID){ measureEigenbasis(NumberTimeSources, cfgID); });
    if (carryError_ > 0) {
        NSL::Logger::info("Every time slice as a source: largest rounding error at {} time slices: {:.1e}", allRange_, carryError_);
    }
} // measureEigenbasis(startConfig)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureK(NSL::size_t startConfig){
    NSL::Logger::info("Start measuring momentum-projected propagators (Hubbard::FermionPropagator); time slices per block: {}; PI, SIGMA storage: {}", timeChunk_(), hostStorage_(this->params_) ? "host" : "device");

    NSL::Tensor<Type> w = wallSources_();
    writeMomentumMeta_(w);

    // free theory: phi = 0, source time 0
    phi_ = Type(0);
    measureK(1, 0);

    const NSL::size_t NumberTimeSources = this->params_["Number Time Sources"].template to<NSL::size_t>();
    forConfigurations_(startConfig, [&](NSL::size_t cfgID){ measureK(NumberTimeSources, cfgID); });
} // measureK(startConfig)


template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureDiagonal(){
    measureDiagonal([this](NSL::size_t t, const NSL::Tensor<Type> & G){ corr_(t, NSL::Ellipsis()) = G; });
}

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureRow(NSL::size_t tsrc){
    measureRow(tsrc, [this](NSL::size_t t, const NSL::Tensor<Type> & G){ corr_(t, NSL::Ellipsis()) = G; });
}

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureColumn(NSL::size_t tsrc){
    measureColumn(tsrc, [this](NSL::size_t t, const NSL::Tensor<Type> & G){ corr_(t, NSL::Ellipsis()) = G; });
}

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureDiagonal(const Sink & sink){
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
    const NSL::size_t Nx = this->params_["Nx"].template to<NSL::size_t>();

    // t=0 term
    { const NSL::Tensor<Type> SU0 = dev_(SIGMA_U_(0,NSL::Ellipsis())), SV0 = dev_(SIGMA_V_(0,NSL::Ellipsis()));
      { auto s = NSL::LinAlg::solve(SV0, NSL::LinAlg::adjoint_view(SU0), false);
        NSL::LinAlg::add_diagonal(s, SIGMA_D_(0,NSL::Ellipsis()));
        std::tie( Qnew_, Dnew_, Vnew_ ) = PropagatorTools::udt( s ); }
      auto U0 = NSL::LinAlg::solve(NSL::LinAlg::mat_mul(Vnew_, SV0) , NSL::LinAlg::diag_embed(1./Dnew_));
      auto T0 = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( SU0, Qnew_ ));
      sink(0, NSL::LinAlg::mat_mul(U0, T0)); }

    // t>0 terms, independent per slice t: blocks [a, b) of SIGMA(t) and PI(t-1)
    const NSL::size_t chunk = timeChunk_();
    for (NSL::size_t a = 1; a < Nt; a += chunk) {
        const NSL::size_t b = std::min(Nt, a + chunk);
        const NSL::Slice S(a, b), P(a - 1, b - 1);
        const NSL::Tensor<Type> PU = dev_(PI_U_(P,NSL::Ellipsis())), PV = dev_(PI_V_(P,NSL::Ellipsis()));
        const NSL::Tensor<Type> SU = dev_(SIGMA_U_(S,NSL::Ellipsis())), SV = dev_(SIGMA_V_(S,NSL::Ellipsis()));
        auto vut = NSL::LinAlg::mat_mul(PV, SU);
        vut *= PI_D_(P,NSL::Ellipsis()).expand_view(Nx,2);
        vut *= SIGMA_D_(S,NSL::Ellipsis()).expand_view(Nx,1);
        auto [uut, ddt, vvt] = factor_(vut);
        auto FkU = NSL::LinAlg::mat_mul(PU, uut);
        auto FkV = NSL::LinAlg::mat_mul(vvt, SV);
        auto s = NSL::LinAlg::solve(FkV, NSL::LinAlg::adjoint_view(FkU), false);
        NSL::LinAlg::add_diagonal(s, ddt);
        auto [Qtt, Dtt, Vtt] = PropagatorTools::udt( s );
        auto Ut = NSL::LinAlg::solve(NSL::LinAlg::mat_mul(Vtt, FkV) , NSL::LinAlg::diag_embed(1./Dtt));
        auto Tt = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( FkU, Qtt ));
        const NSL::Tensor<Type> G = NSL::LinAlg::mat_mul(Ut, Tt);
        for (NSL::size_t t = a; t < b; ++t) { sink(t, G(t-a,NSL::Ellipsis())); }
    }
} // measureDiagonal(sink)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureRow(NSL::size_t tsrc, const Sink & sink){
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();

    // t=0 term
    { const NSL::Tensor<Type> SU0 = dev_(SIGMA_U_(0,NSL::Ellipsis())), SV0 = dev_(SIGMA_V_(0,NSL::Ellipsis()));
      { auto s = NSL::LinAlg::solve(SV0, NSL::LinAlg::adjoint_view(SU0), false);
        NSL::LinAlg::add_diagonal(s, SIGMA_D_(0,NSL::Ellipsis()));
        std::tie( Qnew_, Dnew_, Vnew_ ) = PropagatorTools::udt( s ); }
      auto U0 = NSL::LinAlg::solve(NSL::LinAlg::mat_mul(Vnew_, SV0) , NSL::LinAlg::diag_embed(1./Dnew_));
      auto T0 = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( SU0, Qnew_ ));
      sink(tsrc, NSL::LinAlg::mat_mul(U0, T0)); }

    // t>0 terms, independent per slice t: blocks [a, b) of SIGMA(t) and PI(t-1)
    const NSL::size_t chunk = timeChunk_();
    for (NSL::size_t a = 1; a < Nt; a += chunk) {
        const NSL::size_t b = std::min(Nt, a + chunk);
        const NSL::Slice S(a, b), P(a - 1, b - 1);
        const NSL::Tensor<Type> PU = dev_(PI_U_(P,NSL::Ellipsis())), PV = dev_(PI_V_(P,NSL::Ellipsis()));
        const NSL::Tensor<Type> SU = dev_(SIGMA_U_(S,NSL::Ellipsis())), SV = dev_(SIGMA_V_(S,NSL::Ellipsis()));
        auto vut = NSL::LinAlg::mat_mul(NSL::LinAlg::adjoint(PU),
                                        NSL::LinAlg::solve(SV,NSL::LinAlg::diag_embed(1./SIGMA_D_(S,NSL::Ellipsis()))));
        vut = vut + NSL::LinAlg::mat_mul(NSL::LinAlg::mat_mul(NSL::LinAlg::diag_embed(PI_D_(P,NSL::Ellipsis())),PV),SU);
        auto [Q, D, V] = factor_(vut);
        auto Ut = NSL::LinAlg::mat_mul(SU,NSL::LinAlg::solve(V,NSL::LinAlg::diag_embed(1./D)));
        auto Tt = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( PU, Q));
        for (NSL::size_t t = a; t < b; ++t) {
            const NSL::size_t tt = (t+tsrc)%Nt;
            auto G = NSL::LinAlg::mat_mul(Ut(t-a,NSL::Ellipsis()),Tt(t-a,NSL::Ellipsis()));
            if (tt > tsrc) { sink(tt, -G); } else { sink(tt, G); }
        }
    }
} // measureRow(tsrc, sink)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::measureColumn(NSL::size_t tsrc, const Sink & sink){
    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();

    // t=0 term
    { const NSL::Tensor<Type> SU0 = dev_(SIGMA_U_(0,NSL::Ellipsis())), SV0 = dev_(SIGMA_V_(0,NSL::Ellipsis()));
      { auto s = NSL::LinAlg::solve(SV0, NSL::LinAlg::adjoint_view(SU0), false);
        NSL::LinAlg::add_diagonal(s, SIGMA_D_(0,NSL::Ellipsis()));
        std::tie( Qnew_, Dnew_, Vnew_ ) = PropagatorTools::udt( s ); }
      auto U0 = NSL::LinAlg::solve(NSL::LinAlg::mat_mul(Vnew_, SV0) , NSL::LinAlg::diag_embed(1./Dnew_));
      auto T0 = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( SU0, Qnew_ ));
      sink(tsrc, NSL::LinAlg::mat_mul(U0, T0)); }

    // t>0 terms, independent per slice t: blocks [a, b) of SIGMA(t) and PI(t-1)
    const NSL::size_t chunk = timeChunk_();
    for (NSL::size_t a = 1; a < Nt; a += chunk) {
        const NSL::size_t b = std::min(Nt, a + chunk);
        const NSL::Slice S(a, b), P(a - 1, b - 1);
        const NSL::Tensor<Type> PU = dev_(PI_U_(P,NSL::Ellipsis())), PV = dev_(PI_V_(P,NSL::Ellipsis()));
        const NSL::Tensor<Type> SU = dev_(SIGMA_U_(S,NSL::Ellipsis())), SV = dev_(SIGMA_V_(S,NSL::Ellipsis()));
        auto vut = NSL::LinAlg::mat_mul(NSL::LinAlg::solve(PV, NSL::LinAlg::adjoint(SU), false ),
                                        NSL::LinAlg::diag_embed(1./PI_D_(P,NSL::Ellipsis())));
        vut = vut + NSL::LinAlg::mat_mul(NSL::LinAlg::mat_mul(NSL::LinAlg::diag_embed(SIGMA_D_(S,NSL::Ellipsis())),SV),PU);
        auto [Q, D, V] = factor_(vut);
        auto Ut = NSL::LinAlg::mat_mul(PU,NSL::LinAlg::solve(V,NSL::LinAlg::diag_embed(1./D)));
        auto Tt = NSL::LinAlg::adjoint(NSL::LinAlg::mat_mul( SU, Q));
        for (NSL::size_t t = a; t < b; ++t) {
            const NSL::size_t tt = (t+tsrc)%Nt;
            auto G = NSL::LinAlg::mat_mul(Ut(t-a,NSL::Ellipsis()),Tt(t-a,NSL::Ellipsis()));
            if (tt > tsrc) { sink(tt, G); } else { sink(tt, -G); }
        }
    }
} // measureColumn(tsrc, sink)

template<
    NSL::Concept::isNumber Type,
    NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType,
    NSL::Concept::isDerived<NSL::FermionMatrix::FermionMatrix<Type,LatticeType>> FermionMatrixType
>
void FermionPropagator<Type,LatticeType,FermionMatrixType>::calcPiSigma(NSL::size_t tsrc){

    const NSL::size_t Nt = this->params_["Nt"].template to<NSL::size_t>();
    const NSL::size_t Nx = this->params_["Nx"].template to<NSL::size_t>();

    // calculation of F_k(t) (= f^{-1}_k(t)) using initial SVD
    std::tie(Uk_, expKdiag_, Vk_) = this->hfm_.Lat.svd_hopping(hfm_.sgn_* hfm_.delta_);  // note Uk.expKdiag.Vk = expK
    // F_k(t) = Uk . diag(PI_D_(t)) . V0(t), V0(t) = Vk diag(phiExp(t - tsrc)): built slice by slice (before
    // 2026-12-20 as two (Nt, Nx, Nx) temporaries). PI and SIGMA are built slice by slice with the running
    // factors on the device and stored by put_ (device or host buffers); same operations as before.
    const NSL::Tensor<Type> X = NSL::LinAlg::shift(this->hfm_.phiExp_,-tsrc);       // (Nt, Nx)
    const torch::Tensor Vk = static_cast<torch::Tensor>(Vk_);
    auto V0 = [&](NSL::size_t t){
        return NSL::Tensor<Type>((Vk * static_cast<torch::Tensor>(X(t,NSL::Ellipsis())).unsqueeze(0)).contiguous());
    };
    const NSL::Tensor<Type> Uc(static_cast<torch::Tensor>(Uk_).contiguous().clone());
    PI_D_ = expKdiag_*NSL::LinAlg::exp(hfm_.sgn_*hfm_.mu_);
    SIGMA_D_=PI_D_;

    const bool svd = !this->hfm_.stabilityMethod.compare("SVD");
    auto factor = [&](){
        if (svd) { std::tie( uu_,dd_,vv_ ) = NSL::LinAlg::svd(vu_); }
        else     { std::tie( uu_,dd_,vv_ ) = PropagatorTools::udt(vu_); }
    };

    // PI(0) = F_k(0), SIGMA(Nt-1) = F_k(Nt-1)
    NSL::Tensor<Type> pU(Uc, true), pV = V0(0);
    NSL::Tensor<Type> sU(Uc, true), sV = V0(Nt-1);
    put_(PI_U_, 0, pU);         put_(PI_V_, 0, pV);
    put_(SIGMA_U_, Nt-1, sU);   put_(SIGMA_V_, Nt-1, sV);
    for (NSL::size_t t = 1; t < Nt; ++t) {
        // PI(t)=Fk(t)...Fk(0)
        vu_ = NSL::LinAlg::mat_mul(V0(t), pU);
        vu_ *= PI_D_(t,NSL::Ellipsis()).expand_view(Nx, 1);   // O(Nx^2) left-scale
        vu_ *= PI_D_(t-1,NSL::Ellipsis()).expand_view(Nx, 0); // O(Nx^2) right-scale
        factor();
        pU = NSL::LinAlg::mat_mul(Uc, uu_);
        PI_D_(t,NSL::Ellipsis()) = dd_;
        pV = NSL::LinAlg::mat_mul(vv_, pV);
        put_(PI_U_, t, pU);  put_(PI_V_, t, pV);

        // SIGMA(r)=Fk(Nt-1)...Fk(r), r = Nt-1-t
        const NSL::size_t r = Nt - 1 - t;
        vu_ = NSL::LinAlg::mat_mul(sV, Uc);
        vu_ *= SIGMA_D_(r,NSL::Ellipsis()).expand_view(Nx, 0);   // O(Nx^2) right-scale
        vu_ *= SIGMA_D_(r+1,NSL::Ellipsis()).expand_view(Nx, 1); // O(Nx^2) left-scale
        factor();
        sU = NSL::LinAlg::mat_mul(sU, uu_);
        SIGMA_D_(r,NSL::Ellipsis()) = dd_;
        sV = NSL::LinAlg::mat_mul(vv_, V0(r));
        put_(SIGMA_U_, r, sU);  put_(SIGMA_V_, r, sV);
    }
} // calcPiSigma(tsrc)


} // namespace NSL::Measure::Hubbard

#endif // NSL_FERMION_PROPAGATOR_TPP

