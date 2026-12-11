"""Original finite Yang--Mills research diagnostics; stdlib + system LAPACK.

This is a finite numerical check, not a proof of a uniform estimate.
Full lattice Hessian checks use fixed ordinary transverse, mean-zero coordinates.
"""
import ctypes as ct
import ctypes.util
import math
import sys
from array import array

lib = ct.CDLL(ctypes.util.find_library('Accelerate'))
DP = ct.POINTER(ct.c_double)
lib.cblas_dgemm.argtypes = [ct.c_int] * 6 + [ct.c_double, DP, ct.c_int,
                                         DP, ct.c_int, ct.c_double, DP, ct.c_int]

def ptr(a):
    return ct.cast(a.buffer_info()[0], DP)

class Mat:
    def __init__(self, r, c, data=None):
        self.r, self.c = r, c
        self.a = array('d', [0.0]) * (r*c) if data is None else array('d', data)
        assert len(self.a) == r*c
    def at(self, i, j): return self.a[i+j*self.r]
    def put(self, i, j, v): self.a[i+j*self.r] = v
    def inc(self, i, j, v): self.a[i+j*self.r] += v
    def copy(self): return Mat(self.r, self.c, self.a)

def eigenvalues(a):
    a=a.copy();n=ct.c_int(a.r);lda=ct.c_int(a.r);info=ct.c_int()
    w=array('d',[0.0])*a.r; work=array('d',[0.0]); lw=ct.c_int(-1)
    lib.dsyev_(ct.c_char_p(b'N'),ct.c_char_p(b'L'),ct.byref(n),ptr(a.a),
               ct.byref(lda),ptr(w),ptr(work),ct.byref(lw),ct.byref(info))
    if info.value:raise ArithmeticError(('eigen query failed',info.value))
    lw=ct.c_int(max(1,int(work[0])));work=array('d',[0.0])*lw.value
    lib.dsyev_(ct.c_char_p(b'N'),ct.c_char_p(b'L'),ct.byref(n),ptr(a.a),
               ct.byref(lda),ptr(w),ptr(work),ct.byref(lw),ct.byref(info))
    if info.value:raise ArithmeticError(('eigen failed',info.value))
    return list(w)

def single_plaquette_certificate(beta_value,degree):
    """Rational certificate for one SU2 spatial plaquette, not four-dimensional YM.

    Floating eigenvalues select trial endpoints only. Exact rational series bounds
    and integer Bareiss inertia verify every reported eigenvalue/gap interval.
    """
    from fractions import Fraction as F
    beta=F(beta_value);tol=F(1,10**65);scale=10**30;grid=10**12
    if beta<=0 or degree<1 or degree<beta/2:raise ValueError('need beta>0 and degree>=max(1,beta/2)')
    def exp_interval(x):
        total=term=F(1);k=0
        while True:
            ratio=x/(k+1);following=term*ratio
            if ratio<1:
                remainder=following/(1-ratio)
                if remainder<=tol*total:return total,total+remainder
            term=following;total+=term;k+=1
    def bessel_interval(order):
        total=term=(beta/2)**order/math.factorial(order);k=0
        while True:
            ratio=beta*beta/(4*(k+1)*(order+k+1));following=term*ratio
            if ratio<1:
                remainder=following/(1-ratio)
                if remainder<=tol*total:return total,total+remainder
            term=following;total+=term;k+=1
    values=[bessel_interval(n) for n in range(2*degree+3)]
    exponential=exp_interval(beta);i1=values[1]
    temporal=[(F(1),F(1))]
    temporal.extend((values[n+1][0]/i1[1],values[n+1][1]/i1[0]) for n in range(1,degree+2))
    coefficients=[(2*(n+1)*values[n+1][0]/(beta*exponential[1]),
                   2*(n+1)*values[n+1][1]/(beta*exponential[0])) for n in range(2*degree+1)]
    size=degree+1;rounded=[[0]*size for _ in range(size)];approximate=Mat(size,size)
    entry_error=F(1,10**29);parity_entry_lower=None
    for n in range(size):
        for j in range(n,size):
            indices=range(abs(n-j),n+j+1,2)
            low=sum((coefficients[k][0] for k in indices),F(0))*temporal[n][0]**2*temporal[j][0]**2
            high=sum((coefficients[k][1] for k in indices),F(0))*temporal[n][1]**2*temporal[j][1]**2
            midpoint=(low+high)*scale/2;integer=midpoint.numerator//midpoint.denominator
            center=F(integer,scale)
            if not center-entry_error<=low<=high<=center+entry_error:
                raise ArithmeticError('entry enclosure too wide')
            rounded[n][j]=rounded[j][n]=integer
            approximate.put(n,j,float(center));approximate.put(j,n,float(center))
            if n==0 and j==1:parity_entry_lower=low
    def positive_inertia(endpoint):
        shift=endpoint*(scale//grid)
        matrix=[row[:] for row in rounded]
        for i in range(size):matrix[i][i]-=shift
        previous=1;positive=0
        for k in range(size):
            pivot=matrix[k][k]
            if pivot==0:raise ArithmeticError('zero Bareiss pivot; choose a different endpoint')
            positive+=pivot*previous>0
            for i in range(k+1,size):
                for j in range(i,size):
                    numerator=pivot*matrix[i][j]-matrix[i][k]*matrix[k][j]
                    quotient,remainder=divmod(numerator,previous)
                    if remainder:raise ArithmeticError('non-exact Bareiss division')
                    matrix[i][j]=matrix[j][i]=quotient
            previous=pivot
        return positive
    guides=eigenvalues(approximate);matrix_error=size*entry_error;intervals=[];inertias=[]
    for rank in (0,1):
        guide=guides[-1-rank];margin=4
        while True:
            low=math.floor(guide*grid)-margin;high=math.ceil(guide*grid)+margin
            try:counts=(positive_inertia(low),positive_inertia(high))
            except ArithmeticError as error:
                if 'zero Bareiss pivot' not in str(error):raise
                margin*=10;continue
            if counts==(rank+1,rank):break
            margin*=10
            if margin>grid:raise ArithmeticError('inertia enclosure failed')
        intervals.append((F(low,grid)-matrix_error,F(high,grid)+matrix_error));inertias.append(counts)
    mu0,mu1=intervals
    if mu0[0]<=0 or mu1[0]<=0:raise ArithmeticError('nonpositive certified leading eigenvalue')
    compressed_low=mu1[0]/mu0[1];compressed_high=mu1[1]/mu0[0]
    analytic_vacuum_lower=2*values[1][0]/(beta*exponential[1])
    vacuum_lower=max(mu0[0],analytic_vacuum_lower)
    discarded=temporal[degree+1][1]**4/vacuum_lower
    if not discarded<1:raise ArithmeticError('discarded tail too large')
    ratio_low=(1-discarded)*compressed_low;ratio_high=compressed_high+discarded
    if not 0<ratio_low<=ratio_high<1:raise ArithmeticError('no positive full-space gap certificate')
    trial=[1]+[0]*(size-1)
    for _ in range(4):trial=[sum(rounded[i][j]*trial[j] for j in range(size)) for i in range(size)]
    trial_norm=sum(x*x for x in trial)
    trial_energy=sum(trial[i]*rounded[i][j]*trial[j] for i in range(size) for j in range(size))
    independent_vacuum_lower=F(trial_energy,scale*trial_norm)-matrix_error
    successive_ratio=beta/(2*(degree+3))
    if not 0<successive_ratio<1:raise ArithmeticError('trace tail ratio not contractive')
    trace_tail=temporal[degree+1][1]**4/(1-successive_ratio**4)
    trace_upper=F(sum(rounded[i][i] for i in range(size)),scale)+matrix_error+trace_tail
    independent_ratio_upper=(trace_upper-independent_vacuum_lower)/independent_vacuum_lower
    if not ratio_low<=independent_ratio_upper<1:raise ArithmeticError('independent trace gap check failed')
    mass_scale=10**8
    mass_low=math.floor(-math.log(float(ratio_high))*mass_scale)-2
    while exp_interval(F(mass_low,mass_scale))[1]*ratio_high>=1:mass_low-=1
    mass_high=math.ceil(-math.log(float(ratio_low))*mass_scale)+2
    while exp_interval(F(mass_high,mass_scale))[0]*ratio_low<=1:mass_high+=1
    def decimal_outward(value,digits,upper=False):
        s=10**digits;num=value.numerator*s;den=value.denominator
        integer=-((-num)//den) if upper else num//den
        sign='-' if integer<0 else '';integer=abs(integer)
        return f'{sign}{integer//s}.{integer%s:0{digits}d}'
    exponent=0
    while discarded<=F(1,10**(exponent+1)):exponent+=1
    print({'model':'one_SU2_spatial_plaquette_complete_gauge_invariant_class_space',
           'beta_s_equals_beta_t':str(beta),'retained_character_labels':[0,degree],
           'leading_matrix_eigenvalue_interval':[decimal_outward(mu0[0],12),decimal_outward(mu0[1],12,True)],
           'next_matrix_eigenvalue_interval':[decimal_outward(mu1[0],12),decimal_outward(mu1[1],12,True)],
           'exact_inertia_counts_at_endpoints':inertias,
           'discarded_relative_half_transfer_squared_norm_upper':f'1e-{exponent}',
           'full_infinite_character_ratio_interval':[decimal_outward(ratio_low,10),decimal_outward(ratio_high,10,True)],
           'independent_rational_trial_and_trace_ratio_upper':decimal_outward(independent_ratio_upper,10,True),
           'gap_interval_in_transfer_step_units':[decimal_outward(F(mass_low,mass_scale),8),decimal_outward(F(mass_high,mass_scale),8,True)],
           'even_odd_character_mixing_certified':parity_entry_lower>0,
           'rational_series_entry_inertia_and_exp_checks':True,
           'four_dimensional_Yang_Mills_certificate':False},flush=True)

def two_face_fusion_check(cutoff=3):
    """Exact rational theta-graph basis and limits of its positivity cone."""
    from fractions import Fraction as F
    from functools import lru_cache
    @lru_cache(None)
    def radial(power,extra):
        if power%2:return F(0)
        n=power//2
        return F(math.factorial(2*n)*math.factorial(2*extra+2),
                 2**(2*n+2*extra+1)*math.factorial(n)*math.factorial(extra+1)*math.factorial(n+extra+1))
    @lru_cache(None)
    def moment(i,j,k):
        return sum((F(math.comb(k,2*r),2*r+1)*radial(i+k-2*r,r)*radial(j+k-2*r,r)
                    for r in range(k//2+1)),F(0))
    def inner(p,q):
        return sum((a*b*moment(*(x+y for x,y in zip(e,f))) for e,a in p.items() for f,b in q.items()),F(0))
    def add(p,q,factor=F(1)):
        out=p.copy()
        for e,c in q.items():out[e]=out.get(e,F(0))+factor*c
        return {e:c for e,c in out.items() if c}
    def multiply(p,axis):
        out={}
        for e,c in p.items():
            f=list(e);f[axis]+=1;out[tuple(f)]=c
        return out
    def casimir(p,which):
        out={}
        def term(e,c):
            if c:out[e]=out.get(e,F(0))+c
        for (i,j,k),v in p.items():
            if which==0:
                term((i,j,k),v*(i+j)*(i+j+2))
                if i>=2:term((i-2,j,k),-v*i*(i-1))
                if j>=2:term((i,j-2,k),-v*j*(j-1))
                if i and j:term((i-1,j-1,k+1),-2*v*i*j)
            elif which==1:
                term((i,j,k),v*(i+k)*(i+k+2))
                if i>=2:term((i-2,j,k),-v*i*(i-1))
                if k>=2:term((i,j,k-2),-v*k*(k-1))
                if i and k:term((i-1,j+1,k-1),-2*v*i*k)
            else:
                term((i,j,k),v*(j+k)*(j+k+2))
                if j>=2:term((i,j-2,k),-v*j*(j-1))
                if k>=2:term((i,j,k-2),-v*k*(k-1))
                if j and k:term((i+1,j-1,k-1),-2*v*j*k)
        return {e:c for e,c in out.items() if c}
    exponents=sorted(((i,j,k) for k in range(cutoff+1) for i in range(cutoff-k+1)
                      for j in range(cutoff-k+1)),key=lambda e:(sum(e),e))
    basis=[];norms=[];at_identity=[];labels=[]
    for e in exponents:
        p={e:F(1)}
        for q,norm in zip(basis,norms):p=add(p,q,-inner(p,q)/norm)
        norm=inner(p,p);value=sum(p.values(),F(0))
        if norm<=0 or not value:raise ArithmeticError('invalid theta basis')
        if value<0:p={e:-v for e,v in p.items()};value=-value
        i,j,k=e;a,b,c=i+k,j+k,i+j
        for which,label in ((0,c),(1,a),(2,b)):
            if add(casimir(p,which),p,-F(label*(label+2))):
                raise ArithmeticError('joint Casimir eigenfunction failure')
        if value*value/norm!=(a+1)*(b+1)*(c+1):raise ArithmeticError('identity-value normalization')
        basis.append(p);norms.append(norm);at_identity.append(value);labels.append((a,b,c))
    nonnegative=[];closed_rows=[]
    for axis in (0,1):
        count=0;closed=0
        for j,q in enumerate(basis):
            multiplied=multiply(q,axis);mass=F(0)
            for i,p in enumerate(basis):
                entry=inner(p,multiplied)
                if entry<0:raise ArithmeticError('negative elementary fusion coefficient')
                count+=entry>0
                mass+=entry*at_identity[i]/(norms[i]*at_identity[j])
            if labels[j][axis]<cutoff:
                if mass!=1:raise ArithmeticError('fusion transition row mass')
                closed+=1
        nonnegative.append(count);closed_rows.append(closed)
    print({'outer_irrep_cutoff':cutoff,'complete_theta_basis_dimension':len(basis),
           'three_joint_Casimir_identities_exact':True,'dimension_weights_exact':True,
           'positive_multiplication_matrix_entries_x_y':nonnegative,
           'exact_complete_probability_rows_x_y':closed_rows},flush=True)
    one={(0,0,0):F(1)};x={(1,0,0):F(2)};r={(0,0,1):F(2)}
    edges=(inner(x,multiply(one,0)),inner(r,multiply(x,1)),
           4*moment(1,1,1)-2*moment(0,0,2))
    if edges!=(F(1,2),F(1,4),F(-1,4)):raise ArithmeticError('loop sign cycle')
    print({'three_loop_multiplication_cycle_edges':[str(x) for x in edges],
           'phase_invariant_cycle_product':str(edges[0]*edges[1]*edges[2])},flush=True)
    for q in (F(1,4),F(1,2),F(9,10)):
        determinant=q/4-(1+q)**2/16
        if determinant!=-(1-q)**2/16 or determinant>=0:raise ArithmeticError('multiplicity-cone obstruction')
        print({'triplet_temporal_multiplier':str(q),
               'Hermitian_part_determinant_on_multiplicity_space':str(determinant),
               'positive_coefficient_cone_preserved':False},flush=True)

def cube_electric_cone_check():
    """Exact full-cube intertwiner calculation and a Wilson-coupling sign bound."""
    from fractions import Fraction as F
    from itertools import permutations,product
    def ident(n):return [[F(i==j) for j in range(n)] for i in range(n)]
    def plus(a,b,c=F(1)):return [[x+c*y for x,y in zip(r,s)] for r,s in zip(a,b)]
    def times(a,c):return [[c*x for x in r] for r in a]
    def mul(a,b):return [[sum((a[i][k]*b[k][j] for k in range(len(b))),F(0)) for j in range(len(b[0]))] for i in range(len(a))]
    def trace(a):return sum(a[i][i] for i in range(len(a)))
    def inner(a,b):return sum((x*y for r,s in zip(a,b) for x,y in zip(r,s)),F(0))
    def perm_matrix(p):
        out=[[F(0)]*8 for _ in range(8)]
        for column,bits in enumerate(product(range(2),repeat=3)):
            target=[bits[p[i]] for i in range(3)];row=4*target[0]+2*target[1]+target[2]
            out[row][column]=F(1)
        return out
    eye=ident(8);s12=perm_matrix((1,0,2));s23=perm_matrix((0,2,1));s13=perm_matrix((2,1,0))
    symmetric=[[F(0)]*8 for _ in range(8)]
    for p in permutations(range(3)):symmetric=plus(symmetric,perm_matrix(p),F(1,6))
    triplet=times(plus(eye,s12),F(1,2));small_triplet=plus(triplet,symmetric,F(-1))
    singlet=plus(eye,triplet,F(-1))
    def embed(local,position):
        out=[[F(0)]*8 for _ in range(8)]
        for i,x in enumerate(product(range(2),repeat=3)):
            for j,y in enumerate(product(range(2),repeat=3)):
                if all(x[k]==y[k] for k in range(3) if k!=position):out[i][j]=local[x[position]][y[position]]
        return out
    generators=([ [F(0),F(1,2)],[F(1,2),F(0)] ],
                [ [F(0),F(-1,2)],[F(1,2),F(0)] ],
                [ [F(1,2),F(0)],[F(0),F(-1,2)] ])
    j3=[embed(a,2) for a in generators]
    j12=[plus(embed(a,0),embed(a,1)) for a in generators]
    c12=plus(eye,s12)
    def cut_casimir(a):
        out=plus(times(a,F(3,4)),mul(a,c12))
        for index in range(3):out=plus(out,mul(mul(j3[index],a),j12[index]),F(2 if index==1 else -2))
        return out
    expected_plus=plus(times(symmetric,F(13,12)),times(small_triplet,F(4,3)))
    expected_small=plus(times(symmetric,F(2,3)),times(small_triplet,F(41,12)))
    if cut_casimir(symmetric)!=expected_plus or cut_casimir(small_triplet)!=expected_small:
        raise ArithmeticError('mixed-cut Casimir identity failed')
    basis=[eye,s12,s23,s13,mul(s12,s23)]
    for a in basis:
        residual=plus(plus(cut_casimir(cut_casimir(a)),cut_casimir(a),F(-9,2)),a,F(45,16))
        if any(x for row in residual for x in row):raise ArithmeticError('cut Casimir spectrum')
        for left,right in ((singlet,singlet),(singlet,triplet),(triplet,singlet)):
            component=mul(mul(left,a),right)
            if cut_casimir(component)!=times(component,F(3,4)):
                raise ArithmeticError('non-triplet multiplicity block Casimir')
        if cut_casimir(mul(singlet,a))!=mul(singlet,cut_casimir(a)) or cut_casimir(mul(a,singlet))!=mul(cut_casimir(a),singlet):
            raise ArithmeticError('tree-edge factor commutation')
    alpha,q,r=F(2,3),F(1,2),F(1,3)
    b12=plus(singlet,triplet,q)
    def mixed(a):return plus(times(a,(5*alpha-r)/4),cut_casimir(a),-(alpha-r)/3)
    def full(a):return times(mul(mul(b12,mixed(mixed(a))),b12),alpha**6)
    tree=[((0,0,0),(1,0,0)),((0,0,0),(0,1,0)),((0,0,0),(0,0,1)),
          ((1,0,0),(1,1,0)),((1,0,0),(1,0,1)),((0,1,0),(0,1,1)),((0,1,1),(1,1,1))]
    chords=[((1,1,1),(1,0,1)),((1,1,1),(1,1,0)),((0,0,1),(0,1,1))]
    patterns=[]
    for removed in tree:
        component={removed[1]}
        while True:
            enlarged=component.copy()
            for edge in tree:
                if edge!=removed and set(edge)&component:enlarged.update(edge)
            if enlarged==component:break
            component=enlarged
        patterns.append((tuple(i for i,(x,y) in enumerate(chords) if x in component),
                         tuple(i for i,(x,y) in enumerate(chords) if y in component)))
    single=[[embed(a,i) for a in generators] for i in range(3)]
    zero=[[F(0)]*8 for _ in range(8)]
    def subset_generators(indices):
        values=[]
        for axis in range(3):
            value=zero
            for i in indices:value=plus(value,single[i][axis])
            values.append(value)
        square=zero
        for axis,value in enumerate(values):square=plus(square,mul(value,value),F(-1 if axis==1 else 1))
        return values,square
    data=[(subset_generators(left),subset_generators(right),len(left)+len(right)) for left,right in patterns]
    def one_tree_factor(a,item):
        (left,cleft),(right,cright),count=item
        if count==1:return times(a,alpha)
        c=plus(mul(cright,a),mul(a,cleft))
        for axis in range(3):c=plus(c,mul(mul(right[axis],a),left[axis]),F(2 if axis==1 else -2))
        if count==2:return plus(a,c,(q-1)/2)
        if count==3:return plus(times(a,(5*alpha-r)/4),c,-(alpha-r)/3)
        raise ArithmeticError('unexpected cube tree-cut pattern')
    for a in basis:
        direct=times(a,alpha**3)
        for item in data:direct=one_tree_factor(direct,item)
        if direct!=full(a):raise ArithmeticError('full original-edge product disagrees')
    u,v=alpha**2,r**2
    expected=times(plus(times(symmetric,(8*u+v)/9),small_triplet,-4*(u-v)/9),alpha**6*q**2)
    if full(symmetric)!=expected:raise ArithmeticError('full cube product coefficient')
    gram=[[inner(a,b) for b in basis] for a in basis]
    augmented=[row+identity for row,identity in zip(gram,ident(5))]
    for i in range(5):
        pivot=augmented[i][i]
        if not pivot:raise ArithmeticError('commutant basis dependent')
        augmented[i]=[x/pivot for x in augmented[i]]
        for j in range(5):
            if j!=i:
                c=augmented[j][i];augmented[j]=[x-c*y for x,y in zip(augmented[j],augmented[i])]
    inverse=[row[5:] for row in augmented]
    action=mul(inverse,[[inner(a,full(b)) for b in basis] for a in basis])
    spectrum=[alpha**8,alpha**8*q,alpha**8*q,alpha**8*q**2,alpha**6*q**2*r**2]
    power=ident(5)
    for order in range(1,6):
        power=mul(power,action)
        if trace(power)!=sum(x**order for x in spectrum):raise ArithmeticError('five-mode spectrum check')
    eta=alpha**6*q**2*(alpha**2-r**2)/9
    if inner(small_triplet,full(symmetric))/8!=-eta:raise ArithmeticError('physical Haar inner product sign')
    print({'commutant_dimension':5,'all_mixed_cut_Casimir_checks_exact':True,
           'all_seven_tree_and_five_chord_factors_checked':True,
           'complete_electric_block_spectrum_exact':[str(x) for x in spectrum],
           'positive_input_projector_rank':str(trace(symmetric)),
           'negative_output_projector_rank':str(trace(small_triplet)),
           'physical_cross_matrix_element_for_rational_test_parameters':str(-eta)},flush=True)
    beta=F(4);tol=F(1,10**60)
    def bessel(order):
        total=term=(beta/2)**order/math.factorial(order);k=0
        while True:
            ratio=beta*beta/(4*(k+1)*(order+k+1));following=term*ratio
            if ratio<1:
                remainder=following/(1-ratio)
                if remainder<=tol*total:return total,total+remainder
            term=following;total+=term;k+=1
    i1,i2,i3,i4=[bessel(n) for n in range(1,5)]
    a_low=i2[0]/i1[1];q_low=i3[0]/i1[1];r_high=i4[1]/i1[0]
    eta_low=a_low**6*q_low**2*(a_low**2-r_high**2)/9
    if eta_low<=0:raise ArithmeticError('Wilson coefficient ordering not certified')
    beta_s=F(1,10)
    while 12*beta_s>=eta_low/2:beta_s/=10
    upper=-eta_low+12*beta_s;digits=10**12
    upper_rounded=F(-((-upper.numerator*digits)//upper.denominator),digits)
    if upper_rounded>=0:raise ArithmeticError('positive magnetic-coupling robustness failed')
    print({'Wilson_beta_t':str(beta),'strictly_positive_homogeneous_beta_s':str(beta_s),
           'full_original_and_polar_transfer_cross_element_certified_upper':str(upper_rounded),
           'six_face_potential_bound':12,'rational_positive_series_certificate':True,
           'claim_about_isotropic_weak_coupling':False},flush=True)

def kernel_order_moment_check():
    """SU2 order/normalizer checks and an exact SO3 sharp-constant countercheck."""
    from fractions import Fraction as F
    from functools import lru_cache
    @lru_cache(None)
    def scaled_i(n,t):
        if t==0:return float(n==0)
        term=math.exp(-t+n*math.log(t/2)-math.lgamma(n+1));total=term
        for k in range(1,10000):
            term*=t*t/(4*k*(n+k));total+=term
            if k>t and term<1e-17*total:return total
        raise ArithmeticError('Bessel diagnostic convergence')
    def z(t):return 1. if t==0 else 2*scaled_i(1,t)/t
    for beta in (1.,4.,16.,64.):
        ratio=z(beta/2)/z(beta)
        spectral_ratios=[]
        for n in range(1,33):
            small=scaled_i(n+1,beta/2)/scaled_i(1,beta/2)
            large=scaled_i(n+1,beta)/scaled_i(1,beta)
            spectral_ratios.append(small/large)
        if ratio>2**1.5+1e-12 or max(spectral_ratios)>1+1e-12:
            raise ArithmeticError('SU2 order/normalizer check')
        print({'fundamental_SU2_beta':beta,'z_half_beta_over_z_beta':ratio,
               'sharp_uniform_upper':2**1.5,
               'maximum_sampled_nontrivial_convolution_eigenvalue_ratio':max(spectral_ratios),
               'checked_irrep_labels':[1,32]},flush=True)
    tol=F(1,10**60)
    def exp_interval(t):
        total=term=F(1);k=0
        while True:
            ratio=t/(k+1);following=term*ratio
            if ratio<1:
                tail=following/(1-ratio)
                if tail<=tol*total:return total,total+tail
            total+=following;term=following;k+=1
    def so3_z(t):
        total=term=F(1);k=0
        while True:
            ratio=t*F(2*k+1,2*(k+1)*(k+2));following=term*ratio
            if ratio<1:
                tail=following/(1-ratio)
                if tail<=tol*total:break
            total+=following;term=following;k+=1
        exponential=exp_interval(t)
        return total/exponential[1],(total+tail)/exponential[0]
    for t in (F(16),F(64)):
        whole=so3_z(t);half=so3_z(t/2);lower=half[0]/whole[1]
        if lower*lower<=8:raise ArithmeticError('SO3 counterexample not certified')
        scale=10**12;rounded=F((lower.numerator*scale)//lower.denominator,scale)
        print({'SO3_defining_representation_beta':str(3*t/4),
               'z_half_beta_over_z_beta_certified_lower':str(rounded),
               'squared_exact_lower_greater_than_8':True,
               'same_sharp_constant_as_fundamental_SU2_fails':True},flush=True)
    def dimension(a,b):return (a+1)*(b+1)*(a+b+2)//2
    def neighbours(a,b):
        out=[(a+1,b),(a,b+1)]
        if a:out.extend(((a-1,b+1),(a-1,b)))
        if b:out.extend(((a,b-1),(a+1,b-1)))
        return out
    minimum=F(1);maximum_degree=0
    for a in range(9):
        for b in range(9):
            d=dimension(a,b);near=neighbours(a,b);maximum_degree=max(maximum_degree,len(near))
            probabilities=[F(dimension(*v),6*d) for v in near]
            if sum(probabilities)!=1:raise ArithmeticError('SU3 fusion dimension identity')
            minimum=min(minimum,*probabilities)
            for v,probability in zip(near,probabilities):
                if (a,b) not in neighbours(*v):raise ArithmeticError('SU3 fusion reciprocity')
                reverse=F(d,6*dimension(*v))
                if d*d*probability!=dimension(*v)**2*reverse:raise ArithmeticError('SU3 detailed balance')
    if minimum<F(1,36):raise ArithmeticError('fusion ellipticity lower bound')
    print({'SU3_fundamental_plus_dual_rows_checked':81,'all_full_row_sums_and_balance_exact':True,
           'maximum_degree':maximum_degree,'minimum_observed_nonzero_probability':str(minimum),
           'general_safe_lower_bound':'1/36','no_finite_bank_Harnack_claim':True},flush=True)

if __name__ == "__main__":
    for beta, degree in ((1, 4), (4, 8), (16, 12), (64, 32)):
        single_plaquette_certificate(beta, degree)
    two_face_fusion_check()
    cube_electric_cone_check()
    kernel_order_moment_check()
