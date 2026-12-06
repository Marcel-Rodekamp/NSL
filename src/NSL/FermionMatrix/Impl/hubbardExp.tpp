#ifndef NSL_FERMION_MATRIX_HUBBARD_EXP_TPP
#define NSL_FERMION_MATRIX_HUBBARD_EXP_TPP

#include "Lattice/lattice.hpp"
#include "device.tpp"
#include "hubbardExp.hpp"
#include "../../Matrix.hpp"
#include "sliceObj.tpp"
#include <tuple>
#include <iterator>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace NSL::FermionMatrix {

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::F_(const NSL::Tensor<Type> & psi){
    // We want to compute 
    //        [\exp(δK)]_{xy} \exp(i φ_{iy}) B_t δ_{t,i+1} \psi_{yi}
    // Let us first group things into element-wise multiplications, matrix multiplications, and shifts.
    //        B_t δ_{t,i+1} [\exp(δK)]_{xy} (\exp(i φ_{iy}) \psi_{yi})
    //        |---shift---> |---mat mul---> |--- element-wise mul ---|

    NSL::Tensor<Type> Fpsi = NSL::LinAlg::mat_vec(
    // The needed matrix multiplication is on the spatial index.
        this->Lat.exp_hopping_matrix(sgn_*delta_),
    // To get correct broadcasting we transpose the element-wise multiplication
    // so that each column is Nx big.
        (this->phiExp_ * psi).transpose(-1,-2)
    ).transpose(-1,-2);
    // and then transpose back.

    // Now Fpsi contains
    // [\exp(δK)]_{xy} (\exp(i φ_{iy}) \psi_{yi})
    // What remains is to shift it
    // and apply B
    Fpsi.shift(/*shift*/1,/*dim*/-2,/*boundary*/Type(-1));

    return Fpsi;
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::M(const NSL::Tensor<Type> & psi){
    return psi - this->F_(psi);
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::Mdagger(const NSL::Tensor<Type> & psi){
    /** We derive M† as follows:
      *     M_{tx,iy}   = δ_{xy} δ_{ti} - B_t [exp(δΚ)]_{xy}   exp(+iφ_{iy}  ) δ_{t,i+1}
      *     M_{tx,iy}^* = δ_{xy} δ_{ti} - B_t [exp(δΚ)]_{xy}^* exp(-iφ_{iy}^*) δ_{t,i+1}
      *         = (M^*T)_{iy,tx} = (M†)_{iy,tx}
      * so now we just relabel
      *     M†_{tx,iy}  = δ_{yx} δ_{it} - B_i [exp(δΚ)]_{yx}^* exp(-iφ_{tx}^*) δ_{i,t+1}
      * and massage
      *     M†_{tx,iy}  = δ_{xy} δ_{ti} - B_i [exp(δΚ)†]_{xy} exp(-iφ_{tx}^*) δ_{t+1,i}.
      *                 = δ_{xy} δ_{ti} - B_i [exp(δ^* Κ)]_{xy} exp(-iφ_{tx}^*) δ_{t+1,i}.
      * which simplified slightly as K is Hermitian.
      **/

    /** If we now consider applying M† to ψ_{iy} we get
      *     (M†ψ)_{tx}  = ψ_tx - exp(-iφ_{tx}^*)      δ_{t+1,i} B_i     [exp(δ^* K)]_{xy}  ψ_{iy}
      *                                                         |- * -> |--- matrix multiply ---|
      **/

    NSL::Tensor<Type> BexpKpsi = NSL::LinAlg::mat_vec(
        this->Lat.exp_hopping_matrix(sgn_*NSL::LinAlg::conj(delta_)),
        NSL::LinAlg::transpose(psi,-1,-2)
    ).transpose(-1,-2);

    /** We now need to evaluate
      *     (M†ψ)_{tx}  = ψ_tx - exp(-iφ_{tx}^*)      δ_{t+1,i} expKpsi_{ix}
      *     (M†ψ)_{tx}  = ψ_tx - exp(-iφ_{tx}^*)      δ_{t,i-1} expKpsi_{ix}
      *                          |- element-wise * -->|------- shift ------|
      **/
    BexpKpsi.shift(/*shift*/-1,/*dim*/-2,/*boundary*/Type(-1));

    return psi - ( NSL::LinAlg::conj(this->phiExp_) * BexpKpsi);
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::MMdagger(const NSL::Tensor<Type> & psi){
    /** Let's evaluate MM† using the index representations above.
      *     (MM†)_{tx,iy}   = M_{tx,uz} (M†)_{uz,iy}
      *                     = (δ_{tu} δ_{xz} - [\exp(δK)]_{xz} \exp(i φ_{uz}) B_t δ_{t,u+1} ) 
      *                       (δ_{ui} δ_{zy} - B_i [exp(δ^* Κ)]_{zy} exp(-iφ_{uz}^*) δ_{u+1,i})
      * Note that the first term in each paren is just the identity matrix.
      * So, if we expand the parentheses we can write 
      *     (MM†)_{tx,iy}   = M_{tx,iy} + M†_{tx,iy) - δ_{ti} δ_{xy}
      *                     + [\exp(δK)]_{xz} exp(i φ_{uz}) B_t δ_{t,u+1} B_i [exp(δ^* K)]_{zy} exp(-iφ_{uz}^*) δ_{u+1,i}
      *                     = (M + M† - 1)_{tx,iy} + B_t B_i δ_{t,u+1} δ_{u+1,i} [exp(δK)]_{xz} [exp(δ^* Κ)]_{zy} exp(i (φ-φ^*)_{uz}) 
      *                     = (M + M† - 1)_{tx,iy} + B_t B_i δ_{t,i} [exp(δK)]_{xz}  exp(i (φ-φ^*)_{i-1,z}) [exp(δ^* K)]_{zy}
      *                     = (M + M† - 1)_{tx,iy} + (B_t)^2 δ_{t,i} [exp(δK)]_{xz}  exp(i (φ-φ^*)_{i-1,z}) [exp(δ^* K)]_{zy}
      *                     = (M + M† - 1)_{tx,iy} + [exp(δK)]_{xz} δ_{t,i} exp(i (φ-φ^*)_{i-1,z}) [exp(δ^* K)]_{zy}
      *
      * In the case that phi is real this simplifies because the φ-dependent term is 1 and one finds
      *                     = (M + M† - 1)_{tx,iy} + [exp((δ+δ^*)K)]_{xy}
      **/
    return (this->M(psi) + this->Mdagger(psi) - psi) + NSL::LinAlg::mat_vec(
        this->Lat.exp_hopping_matrix(sgn_*delta_),
        (   NSL::LinAlg::shift(this->phiExp_ * NSL::LinAlg::conj(this->phiExp_), +1, -2)
          * NSL::LinAlg::mat_vec(
                this->Lat.exp_hopping_matrix(sgn_*NSL::LinAlg::conj(delta_)),
                NSL::LinAlg::transpose(psi,-1,-2)
            ).transpose(-1,-2)
        ).transpose(-1,-2)
    ).transpose(-1,-2);
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::MdaggerM(const NSL::Tensor<Type> & psi){
    /** Let's evaluate MM† using the index representations above.
      *     (M†M)_{tx,iy}   = (M†)_{tx,uz} M_{uz,iy}
      *                     = (δ_{tu} δ_{xz} - B_u [exp(δ^* K)]_{xz} exp(-iφ_{tx}^*) δ_{t+1,u})
      *                       (δ_{ui} δ_{zy} - B_u δ_{u,i+1} [exp(δK)]_{zy} exp(+iφ_{iy}) )
      * Note that the first term in each paren is just the identity matrix.
      * So, if we expand the parentheses we can write 
      *     (MM†)_{tx,iy}   = M_{tx,iy} + M†_{tx,iy) - δ_{ti} δ_{xy}
      *                     + B_u^2 δ_{t+1,u} δ_{u,i+1} exp(-iφ_{tx}^*) [exp(δ^* Κ)]_{xz} [exp(δ K)]_{zy} exp(+iφ_{iy})
      *                     = (M + M† - 1)_{tx,iy} + δ_{t+1,i+1} exp(-iφ_{tx}^*) [exp((δ^* + δ) Κ)]_{xy} exp(+iφ_{iy})
      *                     = (M + M† - 1)_{tx,iy} + δ_{t,i} exp(-iφ_{tx}^*) [exp((δ^* + δ) Κ)]_{xy} exp(+iφ_{iy})
      *                     = (M + M† - 1)_{tx,iy} + exp(-iφ_{ix}^*) [exp((δ^* + δ) Κ)]_{xy} exp(+iφ_{iy})
      *
      **/
    return this->M(psi) + this->Mdagger(psi) - psi + NSL::LinAlg::conj(this->phiExp_) * NSL::LinAlg::mat_mul(
        this->Lat.exp_hopping_matrix(sgn_*(NSL::LinAlg::conj(delta_)+delta_)),
        (this->phiExp_ * psi ).transpose(-1,-2)
    ).transpose(-1,-2);
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
Type NSL::FermionMatrix::HubbardExp<Type,LatticeType>::logDetM(){
    const int Nt = this->phi_.shape(0);
    const int Nx = this->phi_.shape(1);

    // having a batch dimension requires a bit more work and refactoring of 
    // this algorithm for now we don't implement it here
    assertm( this->phi_.dim() == 2, "NSL::FermionMatrix::HubbardExp::logDetM; phi must be a 2D tensor" );

    if (this->useBlockedScan_()) { return this->logDetMBlocked_(); }

    NSL::Device device = this->phi_.device();

    NSL::size_t N = NSL::LinAlg::ceil(NSL::LinAlg::log2(static_cast<NSL::RealTypeOf<Type>>(Nt)));
    NSL::size_t full_N = std::pow(2,N);

    if (!this->stabilityMethod.compare("SVD")) {
      // use SVD for the stability decomposition
      this->ensureTreeBuffers_();

      std::tie(Uk_, expKdiag_, Vk_) = this->Lat.svd_hopping(sgn_* delta_);  // note Uk.expKdiag.Vk = expK
      
      // initial SVD of B_t
      Fkt_V_(NSL::Slice(0,Nt),NSL::Ellipsis()) = Vk_ * NSL::LinAlg::shift(this->phiExp_,-1).expand_view(Nx, 1); // zero-copy strided view, no clone
      Fkt_D_(NSL::Slice(0,Nt),NSL::Ellipsis()) = expKdiag_*NSL::LinAlg::exp(sgn_*this->mu_);
      Fkt_U_(NSL::Slice(0,Nt),NSL::Ellipsis()) = Uk_;

      int nnt = Nt;
      int p=0;
      int prime;
      while (nnt>1){
        if (nnt%primes_[p] == 0) {
	   prime=primes_[p];
           nnt /= prime;
	   for (int tt=0;tt<nnt;tt++) {
	      Fkt_U_(tt, NSL::Ellipsis()) = Fkt_U_(prime*tt, NSL::Ellipsis());
	      dd_ = Fkt_D_(prime*tt, NSL::Ellipsis());
	      vv_ = Fkt_V_(prime*tt, NSL::Ellipsis());
	      for (int pr=0;pr<prime-1;pr++){
	         vu_ = NSL::LinAlg::mat_mul(vv_ , Fkt_U_(prime*tt+pr+1, NSL::Ellipsis()));
		 vu_ *= dd_.expand_view(Nx, 1);                                          // O(Nx^2) left-scale: replaces diag(dd_) @ vu_ GEMM
		 vu_ *= Fkt_D_(prime*tt+pr+1, NSL::Ellipsis()).expand_view(Nx, 0);        // O(Nx^2) right-scale: replaces vu_ @ diag(D) GEMM
		 std::tie( uu_, dd_, vv_ ) = NSL::LinAlg::svd(vu_); // note that udt returns tuple (Q, D, (1/D)*R)
		 Fkt_U_(tt, NSL::Ellipsis()) = NSL::LinAlg::mat_mul(Fkt_U_(tt, NSL::Ellipsis()), uu_);
		 vv_ = NSL::LinAlg::mat_mul(vv_,Fkt_V_(prime*tt+pr+1,NSL::Ellipsis()));
		 Fkt_D_(tt, NSL::Ellipsis()) = dd_;
	      	 Fkt_V_(tt, NSL::Ellipsis()) = vv_;
	      }
           }
	} else {
	  p += 1;
	}
      }

      // I express LogDet(1+U.D.V)=LogDet(U)+LogDet(V)+LogDet(U^T.V^T+D)
      // I then perform a QR decomposition on U^T.V^T+D (which is very stable)
      // Note however that I cannot assume that V^{-1}=V^T when mu!=0 or when simulating on a contour, so we must solve for V^{-1} explicitly
      std::tie( uu_, vv_ ) = NSL::LinAlg::qr(NSL::LinAlg::solve(Fkt_V_(0,NSL::Ellipsis()), NSL::LinAlg::adjoint_view(Fkt_U_(0,NSL::Slice(),NSL::Slice())), false)
                                 + NSL::LinAlg::diag(Fkt_D_(0,NSL::Slice()))); // QR decomposition here
				 
      // The final result is LogDet(U)+LogDet(V)+LogDet(Q)+TrLogDiag(R)  (recall that R is upper triangular)
      Type answer = NSL::LinAlg::logdet(Fkt_U_(0,NSL::Slice(),NSL::Slice()))+NSL::LinAlg::logdet(Fkt_V_(0,NSL::Slice(),NSL::Slice()))+NSL::LinAlg::logdet(uu_)+(NSL::LinAlg::log(NSL::LinAlg::diag(vv_))).sum();
      
      answer = Type (answer.real(), std::remainder(answer.imag(), 6.28318530717959));  // mod the imaginary part back to (-pi,pi)
      
      return answer;

    } else

    if (!this->stabilityMethod.compare("QR")) {
      // use UDT (QR) for the stability decomposition
      this->ensureTreeBuffers_();

      std::tie(Uk_, expKdiag_, Vk_) = this->Lat.svd_hopping(sgn_* delta_);  // note Uk.expKdiag.Vk = expK
      
      // initial SVD of B_t
      Fkt_V_(NSL::Slice(0,Nt),NSL::Ellipsis()) = Vk_ * NSL::LinAlg::shift(this->phiExp_,-1).expand_view(Nx, 1); // zero-copy strided view, no clone
      Fkt_D_(NSL::Slice(0,Nt),NSL::Ellipsis()) = expKdiag_*NSL::LinAlg::exp(sgn_*this->mu_);
      Fkt_U_(NSL::Slice(0,Nt),NSL::Ellipsis()) = Uk_;

      int nnt = Nt;
      int p=0;
      int prime;
      while (nnt>1){
        if (nnt%primes_[p] == 0) {
	   prime=primes_[p];
           nnt /= prime;
	   for (int tt=0;tt<nnt;tt++) {
	      Fkt_U_(tt, NSL::Ellipsis()) = Fkt_U_(prime*tt, NSL::Ellipsis());
	      dd_ = Fkt_D_(prime*tt, NSL::Ellipsis());
	      vv_ = Fkt_V_(prime*tt, NSL::Ellipsis());
	      for (int pr=0;pr<prime-1;pr++){
	         vu_ = NSL::LinAlg::mat_mul(vv_ , Fkt_U_(prime*tt+pr+1, NSL::Ellipsis()));
		 vu_ *= dd_.expand_view(Nx, 1);                                          // O(Nx^2) left-scale: replaces diag(dd_) @ vu_ GEMM
		 vu_ *= Fkt_D_(prime*tt+pr+1, NSL::Ellipsis()).expand_view(Nx, 0);        // O(Nx^2) right-scale: replaces vu_ @ diag(D) GEMM
		 std::tie( uu_, dd_, vv_ ) = NSL::LinAlg::udt(vu_); // note that udt returns tuple (Q, D, (1/D)*R)
		 Fkt_U_(tt, NSL::Ellipsis()) = NSL::LinAlg::mat_mul(Fkt_U_(tt, NSL::Ellipsis()), uu_);
		 vv_ = NSL::LinAlg::mat_mul(vv_,Fkt_V_(prime*tt+pr+1,NSL::Ellipsis()));
		 Fkt_D_(tt, NSL::Ellipsis()) = dd_;
	      	 Fkt_V_(tt, NSL::Ellipsis()) = vv_;
	      }
           }
	} else {
	  p += 1;
	}
      }

      // I express LogDet(1+U.D.V)=LogDet(U)+LogDet(V)+LogDet(U^T.V^-1+D)
      // I then perform a QR decomposition on U^T.V^-1+D (which is very stable)
      std::tie( uu_, vv_ ) = NSL::LinAlg::qr( NSL::LinAlg::solve( Fkt_V_(0,NSL::Slice(),NSL::Slice()), NSL::LinAlg::adjoint_view(Fkt_U_(0,NSL::Slice(),NSL::Slice())), false ) + NSL::LinAlg::diag(Fkt_D_(0,NSL::Slice()))); // QR decomposition here

      // The final result is LogDet(U)+TrLogDiag(V)+LogDet(Q)+TrLogDiag(R)  (recall that R and V are upper triangular)
      Type answer = NSL::LinAlg::logdet(Fkt_U_(0,NSL::Slice(),NSL::Slice()))+NSL::LinAlg::logdet(Fkt_V_(0,NSL::Slice(),NSL::Slice()))+NSL::LinAlg::logdet(uu_)+(NSL::LinAlg::log(NSL::LinAlg::diag(vv_))).sum();
      
      answer = Type (answer.real(), std::remainder(answer.imag(), 6.28318530717959));  // mod the imaginary part back to (-pi,pi)
      
      return answer;

    } else if (!this->stabilityMethod.compare("DIRECTINVERSE")) {

    NSL::Tensor<Type> prod(device,full_N,Nx,Nx);
    prod = NSL::eye<Type>(device, Nx).expand(full_N,0);
    NSL::Tensor<Type> sausage = NSL::Matrix::Identity<Type>(device,Nx);
    prod(NSL::Slice(0,Nt),NSL::Ellipsis()) = (this->Lat.exp_hopping_matrix(sgn_*this->delta_)*NSL::LinAlg::exp(sgn_*this->mu_))
    					   * NSL::LinAlg::shift(this->phiExp_,-1).expand(Nx).transpose(1,2);

    // Computing F_{Nt-1}.F_{Nt-2}.....F_0 using a recursive tree structure to minimize lost of precision    
    for (NSL::size_t i=0; i<N; i++) {
        prod(NSL::Slice(0, full_N/std::pow(2,i+1)), NSL::Slice(), NSL::Slice()) = NSL::LinAlg::bmm(prod(NSL::Slice(0, full_N/std::pow(2,i), 2), NSL::Slice(), NSL::Slice()), prod(NSL::Slice(1, full_N/std::pow(2,i), 2), NSL::Slice(), NSL::Slice()));
    }

      sausage = prod(0,NSL::Slice(),NSL::Slice());
      return NSL::LinAlg::logdet1plusF(sausage);
    } else {
      std::cout << "No valid stability method in logdet()!!!" << std::endl;
      exit(1);
    }
}


template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
void NSL::FermionMatrix::HubbardExp<Type,LatticeType>::printMatrix(const NSL::Tensor<Type> & vu, std::string name, int prec){

      int dim = vu.dim();
      std::vector<NSL::size_t> dd =  vu.shape();

      if(dim>2 || dim ==0) {
      	std::cout << "Can only print out nxn or 1xn tensors!" << std::endl;
	return;
      }
      
      std::cout << name << std::endl;
      if (dim==2) {
        for (int i = 0; i< dd[0]; i++) {
          for (int j = 0; j< dd[1]; j++) {
      	      std::cout << std::setprecision(prec) << vu(i,j).real() << "+ " << vu(i,j).imag() << " I, ";
	  };
	  std::cout << std::endl;
        }
        std::cout << std::endl;
     } else if (dim==1) {
       for (int i = 0; i< dd[0]; i++) {
      	      std::cout << std::setprecision(prec) << vu(i).real() << "+ " << vu(i).imag() << " I, " << std::endl;
       }
       std::cout << std::endl;
     }

     return;
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::gradLogDetM(){
    //ToDo: implement


    /**
      * We want to calculate Tr((1+A^-1)^-1 ∂_{xt} A^-1 )
      * This is equal to Tr((1+A^-1)^-1 F_{0}^{-1} F_{1}^{-1} .... F_{t}^{-1})_{i,j} δ_{jx} F_{t+1}^{-1}_{x,k} .... F_{Nt-1}^{-1} ) * i
      * Under the trace we can move the terms cyclicly (is that a real word?)
      *                = Tr( δ_{jx} F_{t+1}^{-1}_{x,k} .... F_{Nt-1}^{-1} (1+A^-1)^-1 F_{0}^{-1} F_{1}^{-1} .... F_{t}^{-1})_{i,j} ) * i
      *                = [ F_{t+1}^{-1} F_{t+2}^{-1} .... F_{Nt-1}^{-1} (1+A^-1)^-1 F_{0}^{-1} F_{1}^{-1} .... F_{t}^{-1}) ]_{x,x} * i
      *
      *                = [FkFkFk(t+1).invAp1.Fk(0).Fk(1)...Fk(t)]_{x,x} * i
      *
      * (Note:  there is no sum over x)
      **/


    // Define things common to all stability methods
    const int Nt = this->phi_.shape(0);
    const int Nx = this->phi_.shape(1);
    const NSL::Device device = this->phi_.device();

    NSL::Tensor<Type> invAp1(device, Nx);
    NSL::Tensor<Type> V(device, Nx, Nx);

    assertm( this->phi_.dim() == 2, "NSL::FermionMatrix::HubbardExp::logDetM; phi must be a 2D tensor" );

    if (this->useBlockedScan_()) { return this->gradLogDetMBlocked_(); }
    this->ensureTreeBuffers_();

    NSL::complex<NSL::RealTypeOf<Type>> II = NSL::complex<NSL::RealTypeOf<Type>> {0,1.0};
    NSL::size_t N = NSL::LinAlg::ceil(NSL::LinAlg::log2(static_cast<NSL::RealTypeOf<Type>>(Nt)));

   
    // Now come the specific stability method parts 
    if (!this->stabilityMethod.compare("DIRECTINVERSE")) {

      // Fk(t) = exp(i phi_{x,t-1})^{-1} * exp(-k)
      Fk_ =  NSL::LinAlg::shift(this->phiExpInv_,+1).expand(Nx) * (this->Lat.exp_hopping_matrix(-1 * sgn_* this->delta_)*NSL::LinAlg::exp(-1 *sgn_*this->mu_));
      NSL::Tensor<Type> Fkt = NSL::eye<Type>(device,Nx);
      Fkt.expand(Nt+std::pow(2,N)-1, 0);
      Fkt(NSL::Slice(0,Nt), NSL::Ellipsis()) = Fk_;
 
      // Computing F_{0}^{-1}.F_{1}^{-1}.....F_{Nt-1}^{-1}
      // FkFkFk(t) = Fk(t).Fk(t+1)....Fk(Nt-1)
      // FkFkFk(t=0) gives A^-1 (see eq. 2.32 of Jan-Lukas' notes in hubbardFermionAction.pdf)
      for(int t = 0;  t < N; t++){        
        Fkt(NSL::Slice(std::pow(2, t), Nt+std::pow(2,t+1)-1),NSL::Ellipsis()) = NSL::LinAlg::mat_mul(
            Fkt(NSL::Slice(0, Nt+std::pow(2,t)-1),NSL::Ellipsis()),
            Fkt(NSL::Slice(std::pow(2, t), Nt+std::pow(2,t+1)-1),NSL::Ellipsis())
        );
      } /* I assume that the above multiplication scheme of Petar's and Finn's is correct--T.L. */

    
      // this gives (1+A^-1)^-1  (see eq. 2.31 of Jan-Lukas' notes in hubbardFermionAction.pdf)
      std::tie( invAp1 , V ) = NSL::LinAlg::eig(Fkt(NSL::size_t(std::pow(2,N)-1),NSL::Ellipsis()));  // calculate eigenvalue decomposition of A^{-1}
      // the 1 has the precision of Type (a double 1. would leave a complex<float> invAp1 unchanged, see LinAlg::udt)
      invAp1 += NSL::RealTypeOf<Type>(1);
      invAp1 = NSL::RealTypeOf<Type>(1)/invAp1;
      invAp1F_(0,NSL::Ellipsis()) = NSL::LinAlg::mat_mul( V , NSL::LinAlg::solve( V,NSL::LinAlg::diag(invAp1),false ) );  // V * (1/(1+A^{-1})) * V^{-1}       

      // first do t=Nt-1 case
      pi_dot_(Nt-1,NSL::Slice()) = II * NSL::LinAlg::diag(
          NSL::LinAlg::mat_mul( Fkt(NSL::size_t(std::pow(2,N)-1),NSL::Ellipsis()), invAp1F_(0,NSL::Ellipsis()) )
      );

      pi_dot_(NSL::Slice(NSL::None,Nt-1),NSL::Ellipsis()) = II * NSL::LinAlg::diagonal(NSL::LinAlg::mat_mul(NSL::LinAlg::mat_mul(Fkt(NSL::Slice(std::pow(2,N),NSL::None),NSL::Ellipsis()),invAp1F_),Fkt(NSL::Slice(0,Nt-1),NSL::Ellipsis())));

      return pi_dot_;
      
    }
    else if (!this->stabilityMethod.compare("QR")) {

      // Binary tree prefix scan replacing the serial Nt-step UDT recurrence with
      // N = ceil(log2(Nt)) batched passes.  Same index structure as DIRECTINVERSE
      // but with REVERSED composition order so that each element accumulates its
      // right-to-left prefix:
      //   new_tree[i+stride] = UDT( tree[i+stride] * tree[i] )   (RIGHT x LEFT)
      // After N passes:
      //   tree[0..Nt-1]             = Fkt_[t] = UDT(Fk(t)*…*Fk(0))
      //   tree[full_N..tree_size-1] = fkt_[k+1] = UDT(Fk(Nt-1)*…*Fk(k+1))
      const NSL::size_t full_N    = NSL::size_t(std::pow(2, N));
      const NSL::size_t tree_size = Nt + full_N - 1;
      const NSL::size_t pad       = full_N - 1;

      NSL::Tensor<Type> U_tree(device, tree_size, Nx, Nx);
      NSL::Tensor<Type> D_tree(device, tree_size, Nx);
      NSL::Tensor<Type> V_tree(device, tree_size, Nx, Nx);

      std::tie(Fkt_U_, expKdiag_, Vk_) = this->Lat.qr_hopping(sgn_* delta_);
      U_tree(NSL::Slice(0, Nt), NSL::Ellipsis()) = Fkt_U_;
      D_tree(NSL::Slice(0, Nt), NSL::Ellipsis()) = expKdiag_ * NSL::LinAlg::exp(sgn_ * this->mu_);
      V_tree(NSL::Slice(0, Nt), NSL::Ellipsis()) = Vk_ * NSL::LinAlg::shift(this->phiExp_, +1).expand_view(Nx, 1);
      { auto id_pad = NSL::eye<Type>(device, Nx).expand(pad, 0);
        U_tree(NSL::Slice(Nt, tree_size), NSL::Ellipsis()) = id_pad;
        D_tree(NSL::Slice(Nt, tree_size), NSL::Ellipsis()) = 1;
        V_tree(NSL::Slice(Nt, tree_size), NSL::Ellipsis()) = id_pad; }

      for (NSL::size_t t = 0; t < N; t++) {
        const NSL::size_t stride = NSL::size_t(std::pow(2, t));
        const NSL::size_t batch  = Nt + stride - 1;
        // M = D_R * V_R @ U_L * D_L  (RIGHT x LEFT → right-to-left prefix)
        NSL::Tensor<Type> batch_M = NSL::LinAlg::mat_mul(
            V_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()),
            U_tree(NSL::Slice(0,      batch),        NSL::Ellipsis()));
        batch_M *= D_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()).expand_view(Nx, 2);
        batch_M *= D_tree(NSL::Slice(0,      batch),        NSL::Ellipsis()).expand_view(Nx, 1);
        auto [batch_Q, batch_D, batch_R] = NSL::LinAlg::udt(batch_M);
        U_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()) = NSL::LinAlg::mat_mul(
            U_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()), batch_Q); // U_R @ Q
        D_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()) = batch_D;
        V_tree(NSL::Slice(stride, stride+batch), NSL::Ellipsis()) = NSL::LinAlg::mat_mul(
            batch_R, V_tree(NSL::Slice(0, batch), NSL::Ellipsis()));             // R @ V_L
      }

      // Extract prefix products into Fkt_ and suffix products into fkt_[1..Nt-1]
      Fkt_U_ = U_tree(NSL::Slice(0, Nt),      NSL::Ellipsis());
      Fkt_D_ = D_tree(NSL::Slice(0, Nt),      NSL::Ellipsis());
      Fkt_V_ = V_tree(NSL::Slice(0, Nt),      NSL::Ellipsis());
      fkt_U_(NSL::Slice(1, Nt), NSL::Ellipsis()) = U_tree(NSL::Slice(full_N, tree_size), NSL::Ellipsis());
      fkt_D_(NSL::Slice(1, Nt), NSL::Ellipsis()) = D_tree(NSL::Slice(full_N, tree_size), NSL::Ellipsis());
      fkt_V_(NSL::Slice(1, Nt), NSL::Ellipsis()) = V_tree(NSL::Slice(full_N, tree_size), NSL::Ellipsis());

      vut_ = NSL::LinAlg::mat_mul(Fkt_V_(NSL::Slice(0,Nt-1),NSL::Ellipsis()),fkt_U_(NSL::Slice(1,Nt),NSL::Ellipsis()));
      
      // diag_embed(D) @ M @ diag_embed(E) == D.expand_view(Nx,2) * M * E.expand_view(Nx,1)
      // avoids allocating two full (Nt-1,Nx,Nx) diagonal matrices (~2x622 MB for large systems)
      std::tie( uut_,ddt_,vvt_ ) = NSL::LinAlg::udt(
          Fkt_D_(NSL::Slice(0,Nt-1),NSL::Ellipsis()).expand_view(Nx, 2) * vut_ * fkt_D_(NSL::Slice(1,Nt),NSL::Ellipsis()).expand_view(Nx, 1)
      );

      Fk_Ut_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = NSL::LinAlg::mat_mul(Fkt_U_(NSL::Slice(0,Nt-1),NSL::Ellipsis()),uut_);
      Fk_Dt_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = ddt_;
      Fk_Vt_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = NSL::LinAlg::mat_mul(vvt_,fkt_V_(NSL::Slice(1,Nt),NSL::Ellipsis()));
      Fk_Ut_(Nt-1,NSL::Ellipsis()) = Fkt_U_(Nt-1,NSL::Ellipsis());
      Fk_Dt_(Nt-1,NSL::Ellipsis()) = Fkt_D_(Nt-1,NSL::Ellipsis());
      Fk_Vt_(Nt-1,NSL::Ellipsis()) = Fkt_V_(Nt-1,NSL::Ellipsis());

      // M + diag_embed(D): add D to the diagonal in-place, avoiding a full (Nt,Nx,Nx) allocation
      { auto solve_result = NSL::LinAlg::solve_triangular(Fk_Vt_, NSL::LinAlg::adjoint_view(Fk_Ut_), false);
        NSL::LinAlg::add_diagonal(solve_result, Fk_Dt_);
        std::tie( Qnewt_, Dnewt_, Vnewt_ ) = NSL::LinAlg::udt( solve_result ); }

      invAp1F_Ut_ = NSL::LinAlg::solve_triangular(NSL::LinAlg::mat_mul(Vnewt_, Fk_Vt_) , NSL::LinAlg::diag_embed(NSL::RealTypeOf<Type>(1.)/Dnewt_));
      invAp1F_Tt_ = NSL::LinAlg::mat_mul(NSL::LinAlg::adjoint_view(Qnewt_), NSL::LinAlg::adjoint_view(Fk_Ut_)); // (AB)^H = B^H A^H: cuBLAS handles transposes natively, avoids gather copy

      // diag(L R)_x = sum_y L_xy R_yx: O(Nt Nx^2) instead of forming the full product, O(Nt Nx^3)
      pi_dot_ = II * (invAp1F_Ut_ * NSL::LinAlg::transpose(invAp1F_Tt_, -1, -2)).sum(-1);

      return pi_dot_;	

    }
    else if (!this->stabilityMethod.compare("SVD")) {

      // calculation of F_k(t) (= f^{-1}_k(t)) using initial SVD
      std::tie(Fkt_U_, expKdiag_, Vk_) = this->Lat.svd_hopping(sgn_* delta_);  // note Uk.expKdiag.Vk = expK
      Fkt_V_ = Vk_ * NSL::LinAlg::shift(this->phiExp_,+1).expand_view(Nx, 1); // zero-copy strided view, no clone
      Fkt_D_ = expKdiag_*NSL::LinAlg::exp(sgn_*this->mu_);

      fkt_V_=Fkt_V_;
      fkt_D_=Fkt_D_;
      fkt_U_=Fkt_U_;

      for (int t=1;t<Nt;t++) {
        // Fkt(t)=Fk(t)...Fk(0)
        vu_ = NSL::LinAlg::mat_mul(Fkt_V_(t,NSL::Ellipsis()), Fkt_U_(t-1,NSL::Ellipsis()));
        vu_ *= Fkt_D_(t,NSL::Ellipsis()).expand_view(Nx, 1);   // O(Nx^2) left-scale
        vu_ *= Fkt_D_(t-1,NSL::Ellipsis()).expand_view(Nx, 0); // O(Nx^2) right-scale
        std::tie( uu_,dd_,vv_ ) = NSL::LinAlg::svd( vu_ );
        Fkt_U_(t,NSL::Ellipsis()) = NSL::LinAlg::mat_mul(Fkt_U_(t,NSL::Ellipsis()),uu_);
        Fkt_D_(t,NSL::Ellipsis()) = dd_;
        Fkt_V_(t,NSL::Ellipsis()) = NSL::LinAlg::mat_mul(vv_,Fkt_V_(t-1,NSL::Ellipsis()));

        // fk(t)=Fk(Nt-1)...Fk(t)
        vu_ = NSL::LinAlg::mat_mul(fkt_V_(Nt-t,NSL::Ellipsis()), fkt_U_(Nt-1-t,NSL::Ellipsis()));
        vu_ *= fkt_D_(Nt-t,NSL::Ellipsis()).expand_view(Nx, 1);   // O(Nx^2) left-scale
        vu_ *= fkt_D_(Nt-1-t,NSL::Ellipsis()).expand_view(Nx, 0); // O(Nx^2) right-scale
        std::tie( uu_,dd_,vv_ ) = NSL::LinAlg::svd( vu_ );
        fkt_U_(Nt-1-t,NSL::Ellipsis()) = NSL::LinAlg::mat_mul(fkt_U_(Nt-t,NSL::Ellipsis()),uu_);
        fkt_D_(Nt-1-t,NSL::Ellipsis()) = dd_;
        fkt_V_(Nt-1-t,NSL::Ellipsis()) = NSL::LinAlg::mat_mul(vv_,fkt_V_(Nt-1-t,NSL::Ellipsis()));
      }

      vut_ = NSL::LinAlg::mat_mul(Fkt_V_(NSL::Slice(0,Nt-1),NSL::Ellipsis()),fkt_U_(NSL::Slice(1,Nt),NSL::Ellipsis()));
      
      // diag_embed(D) @ M @ diag_embed(E) == D.expand_view(Nx,2) * M * E.expand_view(Nx,1)
      // avoids allocating two full (Nt-1,Nx,Nx) diagonal matrices (~2x622 MB for large systems)
      std::tie( uut_,ddt_,vvt_ ) = NSL::LinAlg::svd(
          Fkt_D_(NSL::Slice(0,Nt-1),NSL::Ellipsis()).expand_view(Nx, 2) * vut_ * fkt_D_(NSL::Slice(1,Nt),NSL::Ellipsis()).expand_view(Nx, 1)
      );

      Fk_Ut_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = NSL::LinAlg::mat_mul(Fkt_U_(NSL::Slice(0,Nt-1),NSL::Ellipsis()),uut_);
      Fk_Dt_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = ddt_;
      Fk_Vt_(NSL::Slice(0,Nt-1),NSL::Ellipsis()) = NSL::LinAlg::mat_mul(vvt_,fkt_V_(NSL::Slice(1,Nt),NSL::Ellipsis()));
      Fk_Ut_(Nt-1,NSL::Ellipsis()) = Fkt_U_(Nt-1,NSL::Ellipsis());
      Fk_Dt_(Nt-1,NSL::Ellipsis()) = Fkt_D_(Nt-1,NSL::Ellipsis());
      Fk_Vt_(Nt-1,NSL::Ellipsis()) = Fkt_V_(Nt-1,NSL::Ellipsis());

      // M + diag_embed(D): add D to the diagonal in-place, avoiding a full (Nt,Nx,Nx) allocation
      // Note: I still use QR to stabilize the inverse, even though this is the "SVD" stabilizer routine
      { auto solve_result = NSL::LinAlg::solve(Fk_Vt_, NSL::LinAlg::adjoint_view(Fk_Ut_), false);
        NSL::LinAlg::add_diagonal(solve_result, Fk_Dt_);
        std::tie( Qnewt_, Dnewt_, Vnewt_ ) = NSL::LinAlg::udt( solve_result ); }

      invAp1F_Ut_ = NSL::LinAlg::solve(NSL::LinAlg::mat_mul(Vnewt_, Fk_Vt_) , NSL::LinAlg::diag_embed(NSL::RealTypeOf<Type>(1.)/Dnewt_));
      invAp1F_Tt_ = NSL::LinAlg::mat_mul(NSL::LinAlg::adjoint_view(Qnewt_), NSL::LinAlg::adjoint_view(Fk_Ut_)); // (AB)^H = B^H A^H: cuBLAS handles transposes natively, avoids gather copy

      // diag(L R)_x = sum_y L_xy R_yx: O(Nt Nx^2) instead of forming the full product, O(Nt Nx^3)
      pi_dot_ = II * (invAp1F_Ut_ * NSL::LinAlg::transpose(invAp1F_Tt_, -1, -2)).sum(-1);

      return pi_dot_;

    }
    else {
      std::cout << "No valid stability method gradlogdet()!!!" << std::endl;
      exit(1);
    }

}

//=====================================================================
// Lazy work buffers and the blocked (lean) force
//=====================================================================

namespace HubbardExpDetail {

//! UDT decomposition with pre-pivoting, batched: M = Q diag(D) T.
/*!
 *  The columns of M are sorted by decreasing norm before the (unpivoted) QR, M P = Q R, and
 *  T = diag(D)^{-1} R P^T with D = diag(R). T is then a column permutation of a unit upper
 *  triangular matrix with small off-diagonal entries, which keeps the scales of D apart in long
 *  products (Bai, Lee, Li, Xu, Linear Algebra Appl. 435, 659 (2011)). Without it the scales mix:
 *  on a (7,5) nanotube (436 sites, beta kappa = 24) G = (1 + B ... B)^{-1} at phi = 0 came out
 *  wrong by 1e-2; with it, by 1e-14.
 */
template<NSL::Concept::isNumber Type>
std::tuple<NSL::Tensor<Type>,NSL::Tensor<Type>,NSL::Tensor<Type>> udtPivoted(const NSL::Tensor<Type> & M){
    const torch::Tensor m = M;
    const torch::Tensor perm = torch::argsort(torch::abs(m).square().sum(-2), -1, /*descending=*/true);
    const torch::Tensor idx = perm.unsqueeze(-2).expand_as(m);   // idx[..., i, j] = perm[..., j]
    auto [Q, R] = torch::linalg_qr(torch::gather(m, -1, idx), "reduced");
    torch::Tensor D = torch::diagonal(R, 0, -2, -1).clone();
    torch::Tensor T = torch::empty_like(R).scatter_(-1, idx, R / D.unsqueeze(-1));   // T[..., perm[j]] = (R/D)[..., j]
    return std::make_tuple(NSL::Tensor<Type>(Q), NSL::Tensor<Type>(D), NSL::Tensor<Type>(T));
}

//! The product C Y in UDT form for a plain matrix C and Y = U diag(D) V, batched over the leading
//! dimension: (C U) diag(D) = Q diag(D') T, so C Y = Q diag(D') (T V). Multiplying from the left puts
//! the large scales of D on the columns, where pre-pivoting keeps them apart.
template<NSL::Concept::isNumber Type>
std::tuple<NSL::Tensor<Type>,NSL::Tensor<Type>,NSL::Tensor<Type>> leftProduct(
        const NSL::Tensor<Type> & C, const NSL::Tensor<Type> & U, const NSL::Tensor<Type> & D, const NSL::Tensor<Type> & V){
    const torch::Tensor M = torch::matmul(torch::Tensor(C), torch::Tensor(U)) * torch::Tensor(D).unsqueeze(-2);
    auto [Q, Dn, T] = udtPivoted(NSL::Tensor<Type>(M));
    return std::make_tuple(std::move(Q), std::move(Dn), NSL::LinAlg::mat_mul(T, V));
}

//! Split D = Db Ds into its large part Db (|D| > 1, else 1) and its small part Ds (|D| <= 1, else 1)
template<NSL::Concept::isNumber Type>
std::pair<torch::Tensor, torch::Tensor> splitScales(const NSL::Tensor<Type> & D){
    const torch::Tensor d = D;
    const torch::Tensor big = torch::abs(d) > 1;
    return {torch::where(big, d, torch::ones_like(d)), torch::where(big, torch::ones_like(d), d)};
}

//! G = (1 + U diag(D) V)^{-1}, batched, for unitary U, with the scales of D kept apart:
//! 1 + U D V = U Db (Db^{-1} U^H + Ds V), so G = (Db^{-1} U^H + Ds V)^{-1} Db^{-1} U^H,
//! where Db^{-1} U^H + Ds V has entries of order one (one LU solve).
template<NSL::Concept::isNumber Type>
NSL::Tensor<Type> greens(const NSL::Tensor<Type> & U, const NSL::Tensor<Type> & D, const NSL::Tensor<Type> & V){
    auto [Db, Ds] = splitScales(D);
    const torch::Tensor rhs = torch::Tensor(U).mH() / Db.unsqueeze(-1);   // Db^{-1} U^H
    return NSL::Tensor<Type>(torch::linalg_solve(rhs + Ds.unsqueeze(-1) * torch::Tensor(V), rhs));
}

//! G = (1 + L R^H)^{-1}, batched, for L = UL diag(DL) VL and R = UR diag(DR) VR with UL, UR unitary.
/*!
 *  With R^H = VR^H conj(DR) UR^H and the splits DL = Lb Ls, conj(DR) = Rb Rs:
 *  1 + L R^H = UL Lb [Lb^{-1} UL^H UR Rb^{-1} + Ls (VL VR^H) Rs] Rb UR^H, so
 *  G = UR Rb^{-1} W^{-1} Lb^{-1} UL^H with W (entries of order one) the bracket.
 *  R^H is the product to the right of L, built as a left-multiplication chain of adjoints so that
 *  both factors keep their large scales on the columns.
 */
template<NSL::Concept::isNumber Type>
NSL::Tensor<Type> greensTwoSided(const NSL::Tensor<Type> & UL, const NSL::Tensor<Type> & DL, const NSL::Tensor<Type> & VL,
                                 const NSL::Tensor<Type> & UR, const NSL::Tensor<Type> & DR, const NSL::Tensor<Type> & VR){
    auto [Lb, Ls] = splitScales(DL);
    auto [Rb, Rs] = splitScales(NSL::Tensor<Type>(torch::Tensor(DR).conj().resolve_conj()));
    const torch::Tensor ul = UL, ur = UR;
    const torch::Tensor W = torch::matmul(ul.mH(), ur) / Lb.unsqueeze(-1) / Rb.unsqueeze(-2)
                          + Ls.unsqueeze(-1) * torch::matmul(torch::Tensor(VL), torch::Tensor(VR).mH()) * Rs.unsqueeze(-2);
    const torch::Tensor Y = torch::linalg_solve(W, ul.mH() / Lb.unsqueeze(-1));
    return NSL::Tensor<Type>(torch::matmul(ur / Rb.unsqueeze(-2), Y));
}

} // namespace HubbardExpDetail

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
void NSL::FermionMatrix::HubbardExp<Type,LatticeType>::ensureTreeBuffers_(){
    if (treeBuffersBound_) { return; }

    // NSL::Tensor::operator= deep-copies, so a tensor that must share the storage of another
    // is re-constructed in place with the sharing copy constructor.
    auto rebind = [](NSL::Tensor<Type> & t, auto &&... args){
        std::destroy_at(&t);
        std::construct_at(&t, std::forward<decltype(args)>(args)...);
    };

    TreeBuffers & b = *treeBuffers_;
    if (!b.allocated) {
        const NSL::size_t Nt = this->phi_.shape(0);
        const NSL::size_t Nx = this->Lat.sites();
        const NSL::Device device = this->phi_.device();
        rebind(b.Fk,    device, Nt, Nx, Nx);
        rebind(b.Fkt_U, device, Nt, Nx, Nx);
        rebind(b.Fkt_D, device, Nt, Nx);
        rebind(b.Fkt_V, device, Nt, Nx, Nx);
        rebind(b.fkt_U, device, Nt, Nx, Nx);
        rebind(b.fkt_D, device, Nt, Nx);
        rebind(b.fkt_V, device, Nt, Nx, Nx);
        rebind(b.vut,   device, Nt-1, Nx, Nx);
        rebind(b.ddt,   device, Nt-1, Nx);
        rebind(b.vvt,   device, Nt-1, Nx, Nx);
        rebind(b.Dnewt, device, Nt, Nx);
        rebind(b.Fk_Ut, device, Nt, Nx, Nx);
        rebind(b.Fk_Dt, device, Nt, Nx);
        rebind(b.Fk_Vt, device, Nt, Nx, Nx);
        b.allocated = true;
    }
    rebind(Fk_,     b.Fk);
    rebind(Fkt_U_,  b.Fkt_U);
    rebind(Fkt_D_,  b.Fkt_D);
    rebind(Fkt_V_,  b.Fkt_V);
    rebind(fkt_U_,  b.fkt_U);
    rebind(fkt_D_,  b.fkt_D);
    rebind(fkt_V_,  b.fkt_V);
    rebind(vut_,    b.vut);
    rebind(uut_,    b.vut);    // alias of vut_
    rebind(ddt_,    b.ddt);
    rebind(vvt_,    b.vvt);
    rebind(Qnewt_,  b.Fkt_U);  // alias of Fkt_U_
    rebind(Dnewt_,  b.Dnewt);
    rebind(Vnewt_,  b.fkt_U);  // alias of fkt_U_
    rebind(Fk_Ut_,  b.Fk_Ut);
    rebind(Fk_Dt_,  b.Fk_Dt);
    rebind(Fk_Vt_,  b.Fk_Vt);
    rebind(invAp1F_Ut_, b.fkt_U);  // alias of fkt_U_
    rebind(invAp1F_Tt_, b.Fkt_U);  // alias of Fkt_U_
    treeBuffersBound_ = true;
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::size_t NSL::FermionMatrix::HubbardExp<Type,LatticeType>::defaultBlockSize(){
    const NSL::size_t Nt = this->phi_.shape(0);
    // rho >= spectral radius of K (Gershgorin), so a k-slice product has condition number
    // at most exp(2 k |delta| rho); keep it below e^6 ~ 400.
    const double rho = double(NSL::LinAlg::max(NSL::LinAlg::abs(this->Lat.hopping_matrix()).sum(1)));
    const double x = 2. * double(NSL::LinAlg::abs(delta_)) * rho;
    const double k = (x > 0) ? std::floor(6. / x) : double(Nt);
    return NSL::size_t(std::clamp(k, 1., double(Nt)));
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::size_t NSL::FermionMatrix::HubbardExp<Type,LatticeType>::effectiveBlockSize(){
    const NSL::size_t Nt = this->phi_.shape(0);
    const NSL::size_t k = (blockSize > 0) ? blockSize : this->defaultBlockSize();
    return std::clamp<NSL::size_t>(k, 1, Nt);
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::blockProducts_(NSL::size_t k){
    const NSL::size_t Nt = this->phi_.shape(0);
    const NSL::size_t Nx = this->phi_.shape(1);
    const NSL::size_t nb = (Nt + k - 1) / k;         // number of blocks
    const NSL::size_t Llast = Nt - (nb - 1) * k;     // length of the last block (the others have k slices)

    // B_t = Emu diag(phiS[t]) with phiS[t] = exp(i sgn phi_{t-1}) (cyclic), the slice matrix of the tree force
    const NSL::Tensor<Type> Emu = this->Lat.exp_hopping_matrix(sgn_*delta_) * NSL::LinAlg::exp(sgn_*this->mu_);
    const NSL::Tensor<Type> phiS = NSL::LinAlg::shift(this->phiExp_, +1);

    // C_j = B_{jk}, then C_j <- B_{jk+m} C_j for m = 1 .. L_j - 1, all blocks at once
    NSL::Tensor<Type> C = Emu * phiS(NSL::Slice(0, Nt, k), NSL::Ellipsis()).expand_view(Nx, 1);
    for (NSL::size_t m = 1; m < k; ++m) {
        const NSL::size_t nact = (m < Llast) ? nb : nb - 1;   // the last block may be shorter
        auto Cact = C(NSL::Slice(0, nact), NSL::Ellipsis());   // view into C
        Cact = NSL::LinAlg::mat_mul(Emu,
            phiS(NSL::Slice(m, m + (nact-1)*k + 1, k), NSL::Ellipsis()).expand_view(Nx, 2) * Cact);
    }
    return C;
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
bool NSL::FermionMatrix::HubbardExp<Type,LatticeType>::useBlockedScan_() const {
    if (this->forceScan.compare("blocked") && this->forceScan.compare("tree")) {
        throw std::runtime_error("NSL::FermionMatrix::HubbardExp: forceScan must be \"tree\" or \"blocked\", got \"" + this->forceScan + "\"");
    }
    // "blocked" is implemented for stabilityMethod "QR" only; "SVD" and "DIRECTINVERSE" run the tree scan
    return !this->forceScan.compare("blocked") && !this->stabilityMethod.compare("QR");
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
NSL::Tensor<Type> NSL::FermionMatrix::HubbardExp<Type,LatticeType>::gradLogDetMBlocked_(){
    // Same result as the tree force: pi_dot[t, x] = i [G_t]_{xx} with
    // G_t = (1 + B_t ... B_0 B_{Nt-1} ... B_{t+1})^{-1}; see forceScan for the method.
    assertm( this->phi_.dim() == 2, "NSL::FermionMatrix::HubbardExp::gradLogDetM; phi must be a 2D tensor" );
    if (this->stabilityMethod.compare("QR")) {
        throw std::runtime_error("NSL::FermionMatrix::HubbardExp: forceScan \"blocked\" needs stabilityMethod \"QR\"");
    }
    using HubbardExpDetail::udtPivoted;
    using HubbardExpDetail::leftProduct;
    using HubbardExpDetail::greens;
    using HubbardExpDetail::greensTwoSided;
    const NSL::size_t Nt = this->phi_.shape(0);
    const NSL::size_t Nx = this->phi_.shape(1);
    const NSL::Device device = this->phi_.device();
    const NSL::size_t k = this->effectiveBlockSize();
    const NSL::size_t nb = (Nt + k - 1) / k;
    const NSL::size_t Llast = Nt - (nb - 1) * k;
    const NSL::complex<NSL::RealTypeOf<Type>> II{0, 1.0};
    const auto all = NSL::Ellipsis();

    // Gw[j] = G at the last slice of block j-1, cyclically (Gw[0] = G_{Nt-1}): the G that the
    // wrapping carries through block j.
    NSL::Tensor<Type> Gw(device, nb, Nx, Nx);
    {
        const torch::Tensor C = this->blockProducts_(k);

        // prefix P_j = C_j ... C_0 and adjoint suffix Sig_j = C_j^H ... C_{nb-1}^H (the product
        // C_{nb-1} ... C_j is Sig_j^H), both left-multiplication UDT chains; Sig_0 is not needed.
        std::vector<torch::Tensor> PU(nb), PD(nb), PV(nb), SU(nb), SD(nb), SV(nb);
        {
            // P_0 = C_0 and Sig_{nb-1} = C_{nb-1}^H, as one batch of two
            auto [U, D, V] = udtPivoted(NSL::Tensor<Type>(torch::stack({C[0], C[nb-1].mH()})));
            const torch::Tensor u = U, d = D, v = V;
            PU[0] = u[0]; PD[0] = d[0]; PV[0] = v[0];
            SU[nb-1] = u[1]; SD[nb-1] = d[1]; SV[nb-1] = v[1];
        }
        for (NSL::size_t i = 1; i < nb; ++i) {
            // P_i = C_i P_{i-1} and Sig_s = C_s^H Sig_{s+1} with s = nb-1-i, as one batch of two
            const NSL::size_t s = nb - 1 - i;
            auto [U, D, V] = leftProduct(NSL::Tensor<Type>(torch::stack({C[i], C[s].mH()})),
                NSL::Tensor<Type>(torch::stack({PU[i-1], SU[s+1]})),
                NSL::Tensor<Type>(torch::stack({PD[i-1], SD[s+1]})),
                NSL::Tensor<Type>(torch::stack({PV[i-1], SV[s+1]})));
            const torch::Tensor u = U, d = D, v = V;
            PU[i] = u[0]; PD[i] = d[0]; PV[i] = v[0];
            SU[s] = u[1]; SD[s] = d[1]; SV[s] = v[1];
        }
        torch::Tensor gw = Gw;
        if (nb > 1) {
            // last slice of block j < nb-1: G = (1 + P_j Sig_{j+1}^H)^{-1}
            auto stackRange = [](const std::vector<torch::Tensor> & X, NSL::size_t a, NSL::size_t b){
                return NSL::Tensor<Type>(torch::stack(std::vector<torch::Tensor>(X.begin() + a, X.begin() + b)));
            };
            const torch::Tensor anchors = greensTwoSided(
                stackRange(PU, 0, nb-1), stackRange(PD, 0, nb-1), stackRange(PV, 0, nb-1),
                stackRange(SU, 1, nb),   stackRange(SD, 1, nb),   stackRange(SV, 1, nb));
            gw.slice(0, 1, nb).copy_(anchors);
        }
        // slice Nt-1: G = (1 + P_{nb-1})^{-1}
        const torch::Tensor g0 = greens(NSL::Tensor<Type>(PU[nb-1].unsqueeze(0)), NSL::Tensor<Type>(PD[nb-1].unsqueeze(0)),
                                        NSL::Tensor<Type>(PV[nb-1].unsqueeze(0)));
        gw.slice(0, 0, 1).copy_(g0);
    }

    // the last slices of the blocks: k-1, 2k-1, ..., (nb-1)k-1 and Nt-1
    if (nb > 1) {
        pi_dot_(NSL::Slice(k-1, (nb-1)*k, k), all) = II * NSL::LinAlg::diagonal(Gw(NSL::Slice(1, nb), all));
    }
    pi_dot_(Nt-1, all) = II * NSL::LinAlg::diagonal(Gw(0, all));

    // wrapping: slice t = jk + q of block j (q = 0 .. L_j - 2) gets G_t = B_t G_{t-1} B_t^{-1},
    // B_t = E diag(phiS[t]) (the factor exp(mu) cancels)
    if (k > 1) {
        const NSL::Tensor<Type> E    = this->Lat.exp_hopping_matrix(sgn_*delta_);
        const NSL::Tensor<Type> Einv = this->Lat.exp_hopping_matrix(-1*sgn_*delta_);
        const NSL::Tensor<Type> phiS    = NSL::LinAlg::shift(this->phiExp_, +1);
        const NSL::Tensor<Type> phiSinv = NSL::LinAlg::shift(this->phiExpInv_, +1);
        for (NSL::size_t q = 0; q + 1 < k; ++q) {
            const NSL::size_t nact = (q + 1 < Llast) ? nb : nb - 1;   // the last block may be shorter
            const NSL::Slice rows(q, q + (nact-1)*k + 1, k);
            auto G = Gw(NSL::Slice(0, nact), all);   // view into Gw
            NSL::Tensor<Type> DGD = phiS(rows, all).expand_view(Nx, 2) * G * phiSinv(rows, all).expand_view(Nx, 1);
            G = NSL::LinAlg::mat_mul(NSL::LinAlg::mat_mul(E, DGD), Einv);
            pi_dot_(rows, all) = II * NSL::LinAlg::diagonal(G);
        }
    }
    return pi_dot_;
}

template<NSL::Concept::isNumber Type, NSL::Concept::isDerived<NSL::Lattice::SpatialLattice<Type>> LatticeType>
Type NSL::FermionMatrix::HubbardExp<Type,LatticeType>::logDetMBlocked_(){
    assertm( this->phi_.dim() == 2, "NSL::FermionMatrix::HubbardExp::logDetM; phi must be a 2D tensor" );
    if (this->stabilityMethod.compare("QR")) {
        throw std::runtime_error("NSL::FermionMatrix::HubbardExp: forceScan \"blocked\" needs stabilityMethod \"QR\"");
    }
    const auto all = NSL::Ellipsis();
    const torch::Tensor C = this->blockProducts_(this->effectiveBlockSize());
    const NSL::size_t nb = C.size(0);

    // T = C_{nb-1} ... C_0 = B_{Nt-1} ... B_0, a left-multiplication UDT chain
    auto [TU, TD, TV] = HubbardExpDetail::udtPivoted(NSL::Tensor<Type>(C.slice(0, 0, 1)));
    for (NSL::size_t j = 1; j < nb; ++j) {
        auto [U, D, V] = HubbardExpDetail::leftProduct(NSL::Tensor<Type>(C.slice(0, j, j+1)), TU, TD, TV);
        TU = U; TD = D; TV = V;
    }

    // 1 + U D V = U Db (Db^{-1} U^H + Ds V) (see HubbardExpDetail::greens), so
    // log det(1 + U D V) = log det U + sum log Db + log det(Db^{-1} U^H + Ds V);
    // U is unitary and Db^{-1} U^H + Ds V has entries of order one, so the
    // LU-based log determinants are accurate.
    auto [Db, Ds] = HubbardExpDetail::splitScales(TD);
    const torch::Tensor U = TU(0, all), V = TV(0, all);
    const torch::Tensor db = Db[0], ds = Ds[0];
    const torch::Tensor A = U.mH() / db.unsqueeze(-1) + ds.unsqueeze(-1) * V;
    auto logdet = [](const torch::Tensor & X){
        auto [sign, logabs] = torch::linalg_slogdet(X);
        return torch::log(sign) + logabs;   // sign has modulus 1: log(sign) = i arg(sign)
    };
    const torch::Tensor total = logdet(U) + torch::log(db).sum() + logdet(A);
    const Type answer = total.to(torch::kCPU).template item<Type>();
    return Type(answer.real(), std::remainder(answer.imag(), 6.28318530717959));  // imaginary part back to (-pi, pi)
}

} // namespace FermionMatrix

#endif //NSL_FERMION_MATRIX_HUBBARD_EXP_TPP
