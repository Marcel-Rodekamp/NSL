#ifndef NSL_RadialHMC_TPP
#define NSL_RadialHMC_TPP

#include "Integrator/integrator.tpp"
#include "MarkovChain/markovState.tpp"
#include "Tensor/Factory/like.tpp"
#include "LinAlg.hpp"
#include "complex.hpp"
#include "concepts.hpp"
#include "IO.hpp"
#include "logger.hpp"
#include "stop.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace NSL::MCMC{

// enum Chain{ AllStates, LastState }; Already defined in HMC.tpp in NSL::MCMC namespace

//! The default update before every HMC trajectory: none.
/*!
 * A pre-trajectory update is a callable `bool(NSL::Configuration<Type> &)` run at the start of every HMC
 * trajectory (RadialHMC::generate_). It may change the action through shared state (e.g. the field shift of
 * NSL::MCMC::BridgeLink, a heat-bath update of an auxiliary discrete variable) but not the configuration;
 * returning true makes the trajectory start from the action re-evaluated with the change.
 * */
struct NoPreTrajectory {
    template<typename ConfigurationType>
    bool operator()(ConfigurationType &) { return false; }
};

//! The default step after every stored configuration: none.
/*!
 * A post-store step is a callable `void(NSL::size_t n, const NSL::MCMC::MarkovState<Type> & state)` that
 * generate<Chain::AllStates> runs right after configuration n of the chain is written to the h5 file (also for
 * the first configuration of a new chain, n = 0; configurations already stored when a chain is continued are not
 * passed again). It is meant for measurements on the fly; it must not draw random numbers, or the chain would
 * differ from one generated without it.
 * */
struct NoPostStore {
    template<typename StateType>
    void operator()(NSL::size_t, const StateType &) {}
};

//! The default extra update of every combined update step: none.
/*!
 * An extra update is a callable `MarkovState<Type>(const MarkovState<Type> & state, ActionType & action)` run in every
 * combined update step after the radial updates and before the HMC trajectories, with the action of the HMC. It may
 * change the configuration (and must then return the action value of the new configuration); it must leave the
 * target distribution invariant, e.g. a Metropolis update such as NSL::MCMC::ModeFlip. The acceptance probability
 * and flag of the returned state are those of the input (the HMC sets them again).
 * */
struct NoExtraUpdate {
    template<typename StateType, typename ActionType>
    StateType operator()(const StateType & state, ActionType &) { return state; }
};

template< NSL::Concept::isTemplateDerived<NSL::Integrator::Integrator> IntegratorType,
          NSL::Concept::isTemplateDerived<NSL::Action::Action> ActionType,
          typename PreTrajectoryType = NoPreTrajectory,
          typename PostStoreType = NoPostStore,
          typename ExtraUpdateType = NoExtraUpdate
>
class RadialHMC{
    public:

    RadialHMC(const IntegratorType& integrator, const ActionType& action, NSL::H5IO & h5,
              PreTrajectoryType preTrajectory = PreTrajectoryType{},
              PostStoreType postStore = PostStoreType{},
              ExtraUpdateType extraUpdate = ExtraUpdateType{}):
        r_(1),
        rscaleTensor_(1),
        integrator_(integrator),
        action_(action),
	    h5_(h5),
        preTrajectory_(std::move(preTrajectory)),
        postStore_(std::move(postStore)),
        extraUpdate_(std::move(extraUpdate))
    {}

    //! Generate a single Markov Chain element from the input state 
    /*!
     * This implementation calls the Hybrid/Hamilton Monte Carlo (HMC) algorithm.
     * */
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> generate(const NSL::MCMC::MarkovState<Type> & state){
        return this->generate_<Type>(state);
    }

    //! Generate a Markov Chain (element)
    /*! 
     * \p state, Initial markov chain element
     * \p Nconf, Number of configurations to be generated
     * \p saveFrequency, Number of configurations to be skipped generated
     *                  (default=1)
     *
     * if chain == Chain::AllStates:
     *      Returns a `std::vector<MarkovState<Type>>` of size \f(N_{conf}\f) 
     *      representing the Markov Chain where only every `saveFrequency`s 
     *      element is returned. Only the last state keeps its configuration;
     *      the others keep their scalars (action, weights, acceptance, accepted)
     *      and their configurations are in the h5 file.
     *      Usage Example: Production of independent Markov Chain
     * else:
     *      Returns a `MarkovState<Type>` produced as the \f(N_{conf}\f)s 
     *      element of the Markov Chain
     *      Usage Example: Burn In
     *
     * */


    template<Chain chain, NSL::Concept::isNumber Type>
        std::conditional_t<chain == Chain::AllStates, std::vector<NSL::MCMC::MarkovState<Type>>, NSL::MCMC::MarkovState<Type>> 
    generate(NSL::MCMC::MarkovState<Type> & state, NSL::size_t Nconf, NSL::size_t Nradial, NSL::size_t Nhmc, NSL::RealTypeOf<Type> radialScale, NSL::size_t saveFrequency = 1, std::string baseNode = "markovChain"){
        // ensure that saveFrequency is at least 1. 
        if (saveFrequency <= 0) {
            saveFrequency = 1;
        }

        // ensure Nhmc steps is at least 1. 
        if (Nhmc <= 0) {
            Nhmc = 1;
        }

        // ensure that Nradial is non-negative. 
        if (Nradial < 0) {
            Nradial = 0;
        }

        std::size_t logFrequency = 1;
        if(Nconf >= 100){
            logFrequency = static_cast<NSL::size_t>( 0.01*Nconf );
        }

        // volume, i.e. number of total sites for accept reject in radial update step
        NSL::RealTypeOf<Type> volume = state.configuration["phi"].numel(); 
        if constexpr(chain == Chain::AllStates) {
            // prepare some memory to all states
            std::vector<NSL::MCMC::MarkovState<Type>> MC(Nconf);

            // Put the initial configuration in the 0th element
            
            // check if the file already contains configs and if we are allowed to overwrite them
            NSL::size_t nstart = 0;
            
            if (h5_.exist(baseNode)){
                auto [minConfigID, maxConfigID] = h5_.getMinMaxConfigs(baseNode);
                nstart = maxConfigID;
            }

            if (nstart > 0){
                // this reader looks for the most recent markov state and reads it into the state
                MC[nstart] = state;
                try {
                    h5_.read(MC[nstart], baseNode);
                }
                catch(...) {
                // in case the last markov state is corrupted try again
                    h5_.deleteData(fmt::format("{}/{}",baseNode,nstart));
                    nstart--;
                    MC[nstart] = state;
                    h5_.read(MC[nstart], baseNode, nstart);
                }

            } else{
                MC[nstart] = state;
                NSL::Logger::info("HMC: Starting new Markov Chain");
                h5_.write(MC[nstart],fmt::format("{}/{}",baseNode,nstart));
                postStore_(nstart, MC[nstart]);
            }

            double runningAcceptance = 0;
            double runningRadialAcceptance = 0;
            // generate Nconf-1 configurations
            auto mc_time = NSL::Logger::start_profile("HMC");
            for(NSL::size_t n = nstart+1; n < Nconf; ++n){
                auto tmp = MC[n-1];
                
                // between each configuration generate saveFrequency which 
                // are not used for measurements
                for(NSL::size_t m = 0; m < saveFrequency-1; ++m){
                    // radial update steps in a single combined step
                    for (NSL::size_t n_radial = 0; n_radial < Nradial; ++n_radial){
                        tmp = this->radialgenerate_(tmp, volume, radialScale);
                        runningRadialAcceptance += static_cast<double>(tmp.accepted);
                    }
                    tmp = extraUpdate_(tmp, action_);
                    // HMC steps in a single combined step
                    for (NSL::size_t n_hmc = 0; n_hmc < Nhmc; ++n_hmc){
                        tmp = this->generate_(tmp);
                        runningAcceptance += static_cast<double>(tmp.accepted);
                    }
                }

                // Combined update step
                // radial update steps in a single combined step
                for (NSL::size_t n_radial = 0; n_radial < Nradial; ++n_radial){
                    tmp = this->radialgenerate_(tmp, volume, radialScale);
                    runningRadialAcceptance += static_cast<double>(tmp.accepted);
                }
                tmp = extraUpdate_(tmp, action_);
                // HMC steps in a single combined step
                for (NSL::size_t n_hmc = 0; n_hmc < Nhmc - 1; ++n_hmc){
                    tmp = this->generate_(tmp);
                    runningAcceptance += static_cast<double>(tmp.accepted);
                }
                MC[n] = this->generate_(tmp);
                h5_.write(MC[n],fmt::format("{}/{}",baseNode,n));
                postStore_(n, MC[n]);
                // Release the field of state n-1: it is in the h5 file, and keeping it would hold one (Nt, Nx)
                // field per stored configuration in memory for the whole run (on the GPU: the production memory
                // growth seen in the trion runs, 2026-12-18). The returned chain keeps every state's scalars.
                MC[n-1].configuration.clear();
                runningAcceptance += static_cast<double>(MC[n].accepted);

                if (n % logFrequency == 0){
                    if (Nradial != 0){
                        NSL::Logger::info("HMC: {}/{}; Running Radial Acceptance Rate {:.6}%", n, Nconf, runningRadialAcceptance*100./((n-nstart)*saveFrequency*Nradial));
                    }
                    NSL::Logger::info("HMC: {}/{}; Running Acceptance Rate: {:.6}%", n, Nconf, runningAcceptance*100./((n-nstart)*saveFrequency*Nhmc));
                    NSL::Logger::elapsed_profile(mc_time);
                }

                // safe early stop (NSL::Stop): configuration n is stored and flushed
                if (NSL::Stop::requested()) {
                    NSL::Logger::warn("HMC: stop requested ({}); configuration {} is stored. Run again to continue the chain.",
                        NSL::Stop::signalName(), n);
                    MC.resize(n+1);
                    break;
                }
            }

            NSL::Logger::stop_profile(mc_time);

            // return the Markov Chain
            return MC;
        } else {

            // for Chain::LastState we only need a new state that becomes overwritten over and over again.
            NSL::MCMC::MarkovState<Type> newState = state;

            // generate Nconf-1 configurations
            // As none is returned we just multiply the number of configurations
            completedSteps_ = 0;
            for(NSL::size_t n = 1; n < Nconf*saveFrequency; ++n){
                // radial update steps in a single combined step
                for (NSL::size_t n_radial = 0; n_radial < Nradial; ++n_radial){
                    newState = this->radialgenerate_(newState, volume, radialScale);
                }
                newState = extraUpdate_(newState, action_);
                // HMC steps in a single combined step
                for (NSL::size_t n_hmc = 0; n_hmc < Nhmc; ++n_hmc){
                    newState = this->generate_(newState);
                }
                completedSteps_ = n;
                if (n % logFrequency == 0){
                    NSL::Logger::info("HMC: {}/{}", n, Nconf);
                }
                // safe early stop (NSL::Stop): the caller decides whether to store newState
                if (NSL::Stop::requested()) {
                    NSL::Logger::warn("HMC: stop requested ({}) after {} of {} steps.",
                        NSL::Stop::signalName(), n, Nconf*saveFrequency-1);
                    break;
                }
            }

            // return the Markov Chain
            return newState;
        }
    }

    template<Chain chain, NSL::Concept::isNumber Type>
        std::conditional_t<chain == Chain::AllStates, std::vector<NSL::MCMC::MarkovState<Type>>, NSL::MCMC::MarkovState<Type>> 
    generate(NSL::Configuration<Type> & config, NSL::size_t Nconf, NSL::size_t Nradial, NSL::size_t Nhmc, NSL::RealTypeOf<Type> radialScale, NSL::size_t saveFrequency = 1){
        NSL::MCMC::MarkovState<Type> initialState(
            /*Configuration                        */ config,
            /*Action Value                         */ this->action_(config),
            /*Acceptance Probability               */ 1.,
            /*Markov Time                          */ 1 ,
            /*accepted                             */ true
        );
        return this->generate<chain,Type>(initialState, Nconf, Nradial, Nhmc, radialScale, saveFrequency);
    }

    // a single pure HMC update
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> generate(NSL::Configuration<Type> & config){
        NSL::MCMC::MarkovState<Type> initialState(
            /*Configuration                        */ config,
            /*Action Value                         */ this->action_(config),
            /*Acceptance Probability               */ 1.,
            /*Markov Time                          */ 1 ,
            /*accepted                             */ true
        );
        return this->generate_<Type>(initialState);
    }

    // a single radial HMC update
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> generate(NSL::Configuration<Type> & config, NSL::RealTypeOf<Type> radialScale){
        NSL::MCMC::MarkovState<Type> initialState(
            /*Configuration                        */ config,
            /*Action Value                         */ this->action_(config),
            /*Acceptance Probability               */ 1.,
            /*Markov Time                          */ 1 ,
            /*accepted                             */ true
        );
        NSL::RealTypeOf<Type> volume = config["phi"].numel(); // volume, i.e. number of total sites for accept reject in radial update step
        return this->radialgenerate_<Type>(initialState, volume, radialScale);
    }

    

    //! One combined update, as one step of generate: Nradial radial updates, the extra update (e.g. mode flips)
    //! and Nhmc HMC trajectories. If hmcAcceptance is given, e^{-dH} of each HMC trajectory is appended.
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> step(NSL::MCMC::MarkovState<Type> state, NSL::size_t Nradial, NSL::size_t Nhmc,
                                      NSL::RealTypeOf<Type> radialScale, std::vector<double> * hmcAcceptance = nullptr){
        const NSL::RealTypeOf<Type> volume = state.configuration["phi"].numel();
        for (NSL::size_t n_radial = 0; n_radial < Nradial; ++n_radial){
            state = this->radialgenerate_(state, volume, radialScale);
        }
        state = extraUpdate_(state, action_);
        for (NSL::size_t n_hmc = 0; n_hmc < std::max<NSL::size_t>(Nhmc, 1); ++n_hmc){
            state = this->generate_(state);
            if (hmcAcceptance) { hmcAcceptance->push_back(static_cast<double>(state.acceptanceProbability)); }
        }
        return state;
    }

    //! Number of MD steps per trajectory of the integrator (Leapfrog, LeapfrogRealForce,
    //! ExactFourierAcceleration); the trajectory length stays fixed.
    void setNumberSteps(NSL::size_t numberSteps){ integrator_.setNumberSteps(numberSteps); }
    NSL::size_t numberSteps() const { return integrator_.numberSteps(); }

    //! Number of combined update steps done by the last generate<Chain::LastState> call:
    //! Nconf*saveFrequency-1, or fewer if it stopped early on a signal (see NSL::Stop).
    NSL::size_t completedSteps() const { return completedSteps_; }

    //! An update that throws or yields a NaN energy is rejected and logged; after this
    //! many failures in a row (default 10) the run is aborted with an exception.
    void setMaxConsecutiveFailures(NSL::size_t n) { maxConsecutiveFailures_ = n; }

    protected:

    //! Implementation of the HMC
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> generate_(const NSL::MCMC::MarkovState<Type> & stateIn){

        // update before the trajectory (e.g. the bridge link heat bath); it may change the action
        NSL::MCMC::MarkovState<Type> state = stateIn;
        if (preTrajectory_(state.configuration)) {
            state.actionValue = this->action_(state.configuration);
        }

        // sample momentum (unit mass unless the integrator defines a mass matrix)
        NSL::Configuration<Type> momentum = NSL::Integrator::sampleMomentum(integrator_, state.configuration);

        std::string failure;
        try {
            // use integrator to generate proposal
            auto [proposal_config,proposal_momentum] = this->integrator_(state.configuration,momentum);

            // compute the Action
            Type proposal_S = this->action_(proposal_config);

            // compute the Hamiltonian H = K(p) + S, K(p) = p^2/2 for unit mass
            // Starting point of the trajectory
            Type starting_H = state.actionValue;
            starting_H += NSL::Integrator::kineticEnergy(integrator_, momentum);

            // End point of the trajectory i.e. proposal
            Type proposal_H = proposal_S;
            proposal_H += NSL::Integrator::kineticEnergy(integrator_, proposal_momentum);

            // We always assume real part of the action, i.e. automatic reweighting
            // for complex actions!
            const NSL::RealTypeOf<Type> logAcceptance = NSL::real(starting_H - proposal_H);
            const double r = r_.rand()[0];

            // A non-finite energy difference is a rejection with probability 0, also when
            // e^{-dH} would be infinite (an overflow in the proposal must never be accepted).
            // +-inf is a diverged trajectory; NaN is a numerical breakdown and counts as a failure.
            if (std::isnan(logAcceptance)) {
                failure = fmt::format("the energy difference is NaN (H at the start: {}, at the end: {})",
                                      NSL::real(starting_H), NSL::real(proposal_H));
            } else if (!std::isfinite(logAcceptance)) {
                hmcFailures_ = 0;
                return rejected_(state);
            } else {
                hmcFailures_ = 0;
                const NSL::RealTypeOf<Type> acceptanceProb = NSL::LinAlg::exp(logAcceptance);

                // accept reject
                if ( r <= acceptanceProb ){
                    return NSL::MCMC::MarkovState<Type>{
                        proposal_config,
                        proposal_S,
                        acceptanceProb,
                        state.markovTime+1,
                        true
                        /*For this algorithm there are no weights to be added*/
                    };
                } else {
                    return NSL::MCMC::MarkovState<Type>(
                        state.configuration,
                        state.actionValue,
                        acceptanceProb,
                        state.markovTime+1,
                        false
                    );
                }
            }
        } catch (const std::exception & e) {
            failure = e.what();
        } catch (...) {
            failure = "unknown exception";
        }
        failed_(hmcFailures_, "HMC trajectory", failure);
        return rejected_(state);
    }

    //! Implementation of the HMC radial update
    // Only implemented for one field component at every lattice site!
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> radialgenerate_(const NSL::MCMC::MarkovState<Type> & state, NSL::RealTypeOf<Type> volume, NSL::RealTypeOf<Type> radialScale){
        NSL::RealTypeOf<Type> rscale_ = rscaleTensor_.lognormal(0., radialScale)[0];

        std::string failure;
        try {
            // compute the Action
            NSL::Configuration<Type> config_imag (state.configuration,true);
            NSL::Configuration<Type> config_real (state.configuration,true);
            for(auto & [key,field]: state.configuration){
                config_imag[key].real() = 0;
                config_real[key].imag() = 0;
            }

            // we only want to scale the real part of the configuration
            NSL::Configuration<Type> proposal_config = static_cast<Type>(rscale_) * config_real + config_imag;
            Type proposal_S = this->action_(proposal_config);

            // Starting point of the trajectory
            Type starting_S = state.actionValue;

            // We always assume real part of the action, i.e. automatic reweighting
            // for complex actions!
            const NSL::RealTypeOf<Type> logAcceptance = NSL::real(starting_S - proposal_S) + volume * NSL::LinAlg::log(rscale_);
            const double r = r_.rand()[0];

            // non-finite: rejected with probability 0 (NaN counts as a failure), as in generate_
            if (std::isnan(logAcceptance)) {
                failure = fmt::format("the action difference is NaN (S at the start: {}, of the proposal: {})",
                                      NSL::real(starting_S), NSL::real(proposal_S));
            } else if (!std::isfinite(logAcceptance)) {
                radialFailures_ = 0;
                return rejected_(state);
            } else {
                radialFailures_ = 0;
                const NSL::RealTypeOf<Type> acceptanceProb = NSL::LinAlg::exp(logAcceptance);

                // accept reject
                if ( r <= acceptanceProb ){
                    return NSL::MCMC::MarkovState<Type>{
                        proposal_config,
                        proposal_S,
                        acceptanceProb,
                        state.markovTime+1,
                        true
                        /*For this algorithm there are no weights to be added*/
                    };
                } else {
                    return NSL::MCMC::MarkovState<Type>(
                        state.configuration,
                        state.actionValue,
                        acceptanceProb,
                        state.markovTime+1,
                        false
                    );
                }
            }
        } catch (const std::exception & e) {
            failure = e.what();
        } catch (...) {
            failure = "unknown exception";
        }
        failed_(radialFailures_, "radial update", failure);
        return rejected_(state);
    }

    //! The state after a rejected (or failed) update: acceptance probability 0
    template<NSL::Concept::isNumber Type>
    NSL::MCMC::MarkovState<Type> rejected_(const NSL::MCMC::MarkovState<Type> & state) const {
        return NSL::MCMC::MarkovState<Type>(
            state.configuration,
            state.actionValue,
            NSL::RealTypeOf<Type>(0),
            state.markovTime+1,
            false
        );
    }

    //! A failed update (exception or NaN) is rejected and logged; after
    //! maxConsecutiveFailures_ failures in a row the run is aborted.
    void failed_(NSL::size_t & counter, const char * update, const std::string & what){
        ++counter;
        NSL::Logger::warn("{} failed and is rejected ({} in a row): {}", update, counter, what);
        if (counter >= maxConsecutiveFailures_) {
            throw std::runtime_error(fmt::format(
                "{} failed {} times in a row; last error: {}", update, counter, what));
        }
    }

    private:
    //! ToDo: We need to implement a proper RNG class!
    NSL::Tensor<double> r_;
    NSL::Tensor<double> rscaleTensor_;
    IntegratorType integrator_;
    ActionType action_;

    NSL::H5IO h5_;
    PreTrajectoryType preTrajectory_;
    PostStoreType postStore_;
    ExtraUpdateType extraUpdate_;

    //! combined update steps of the last generate<Chain::LastState> call
    NSL::size_t completedSteps_ = 0;
    //! failed updates in a row (exception or NaN), per update type
    NSL::size_t hmcFailures_ = 0;
    NSL::size_t radialFailures_ = 0;
    NSL::size_t maxConsecutiveFailures_ = 10;

}; // RadialHMC

} // namespace NSL::MCMC

#endif //NSL_HMC_TPP
