#!/usr/bin/env python3
"""Portable recheck of archived finite transfer calculations (not original file).
Python 3 and SymPy (exact cube algebra). NumPy is optional, for --guess.
All asserted enclosures use integers/Fraction or SymPy Rational, not NumPy.
Run: python3 replay_finite_transfer.py [--guess]
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product, permutations
from math import factorial, comb, floor, ceil
import sys
import sympy as sp

@lru_cache(None)
def series(beta, order=None, tol=F(1,10**65)):
    # exp(beta) if order is None; I_order(beta) otherwise
    assert beta >= 0
    term = F(1) if order is None else (beta/2)**order/factorial(order)
    total = term
    j = 0
    while True:
        ratio = beta/(j+1) if order is None else beta**2/(4*(j+1)*(order+j+1))
        nxt = term*ratio
        if ratio<1 and nxt <= tol*total*(1-ratio):
            return total,total+nxt/(1-ratio)
        term=nxt; total+=term; j+=1

def div_interval(a,b):
    assert b[0]>0
    return a[0]/b[1],a[1]/b[0]

def outward(x,d,upper=False):
    n=x*10**d
    i=ceil(n) if upper else floor(n)
    return ('-' if i<0 else '')+f'{abs(i)//10**d}.{abs(i)%10**d:0{d}d}'

def inertia(a,shift):
    b=[row[:] for row in a]; prev=1; pos=0; n=len(b)
    for i in range(n): b[i][i]-=shift
    for i in range(n):
        pivot=b[i][i]
        if not pivot: return None
        pos += int(pivot*prev>0)
        for j in range(i+1,n):
            for k in range(j,n):
                v,r=divmod(pivot*b[j][k]-b[j][i]*b[i][k],prev)
                assert r==0
                b[j][k]=b[k][j]=v
        prev=pivot
    return pos

# Archived outward-rounded bounds; independently require containment.
ARCHIVE={1:('0.0029480247','0.0029480249','5.82661987','5.82661992'),
4:('0.0391168690','0.0391168692','3.24120144','3.24120150'),
16:('0.0311883987','0.0311883996','3.46770904','3.46770911'),
64:('0.0298407827','0.0298407829','3.51187924','3.51187930')}

GRIDS={1:((416141190360,416141190369),(1226794541,1226794550)),
4:((121230897389,121230897398),(4742173142,4742173151)),
16:((80110485953,80110485962),(2498517781,2498517790)),
64:((73179251436,73179251445),(2183726144,2183726153))}
TRACE_UP={1:"0.0029501179",4:"0.0410838101",16:"0.0322914777",64:"0.0307784423"}
TAIL_EXP={1:17,4:16,16:9,64:14}

def plaquette(beta,J,use_guess=False):
    beta=F(beta); assert J>=max(1,beta/2)
    vals=[series(beta,n) for n in range(2*J+3)]
    k=[(F(1),F(1))]+[div_interval(vals[n+1],vals[1]) for n in range(1,J+2)]
    e=series(beta); a=[tuple(2*(n+1)*v/beta for v in div_interval(vals[n+1],e)) for n in range(2*J+1)]
    N=J+1; scale=10**30; grid=10**12; er=F(1,10**29); E=N*er
    A=[[0]*N for _ in range(N)]
    for n in range(N):
        for m in range(n,N):
            R=range(abs(n-m),n+m+1,2)
            lo=k[n][0]**2*k[m][0]**2*sum(a[r][0] for r in R)
            hi=k[n][1]**2*k[m][1]**2*sum(a[r][1] for r in R)
            A[n][m]=A[m][n]=floor((lo+hi)*scale/2)
            center=F(A[n][m],scale)
            assert center-er<=lo<=hi<=center+er
            if (n,m)==(0,1): assert lo>0
    if use_guess:
        import numpy as np
        guess=np.linalg.eigvalsh(np.array(A,dtype=float)/scale)
    intervals=[]; count_pairs=[]; grid_pairs=[]
    for rank in range(2):
        if use_guess:
            g=guess[-1-rank]; margin=4
            while margin<=grid:
                lo=floor(g*grid)-margin; hi=ceil(g*grid)+margin
                counts=inertia(A,lo*(scale//grid)),inertia(A,hi*(scale//grid))
                if counts==(rank+1,rank): break
                margin*=10
            else: raise ArithmeticError('failed exact inertia')
        else:
            lo,hi=GRIDS[int(beta)][rank]
            counts=inertia(A,lo*(scale//grid)),inertia(A,hi*(scale//grid))
            assert counts==(rank+1,rank)
        count_pairs.append(counts); grid_pairs.append((lo,hi)); intervals.append((F(lo,grid)-E,F(hi,grid)+E))
    u,v=intervals; assert min(u[0],v[0])>0
    z=2*vals[1][0]/(beta*e[1]); eps=k[J+1][1]**4/max(z,u[0]); assert eps<=F(1,10**TAIL_EXP[int(beta)])<1
    low=(1-eps)*v[0]/u[1]; high=v[1]/u[0]+eps; assert 0<low<=high<1
    trial=[1]+[0]*J
    for _ in range(4): trial=[sum(aij*x for aij,x in zip(row,trial)) for row in A]
    ell=F(sum(trial[i]*sum(A[i][j]*trial[j] for j in range(N)) for i in range(N)),scale*sum(x*x for x in trial))-E
    q=beta/(2*(J+3)); assert q<1
    trace=F(sum(A[i][i] for i in range(N)),scale)+E+k[J+1][1]**4/(1-q**4)
    assert ell>0
    trace_ratio=(trace-ell)/ell; assert low<=trace_ratio<=F(TRACE_UP[int(beta)])<1
    L,U,gl,gu=map(F,ARCHIVE[int(beta)])
    assert L<=low<=high<=U
    assert series(gl)[1]*high<1 and series(gu)[0]*low>1
    print('plaquette',str(beta),J,'compressed grids',grid_pairs,'inertia',count_pairs,
          'ratio',outward(low,10),outward(high,10,True),'archived gap interval',str(gl),str(gu),
          'eps upper',outward(eps,21,True),'trace upper',outward(trace_ratio,10,True),flush=True)

@lru_cache(None)
def radial(p,r):
    if p%2:return F(0)
    n=p//2
    return F(factorial(2*n)*factorial(2*r+2),2**(2*n+2*r+1)*factorial(n)*factorial(r+1)*factorial(n+r+1))
@lru_cache(None)
def moment(i,j,k):
    return sum((F(comb(k,2*r),2*r+1)*radial(i+k-2*r,r)*radial(j+k-2*r,r) for r in range(k//2+1)),F(0))
def add(p,q,s=F(1)):
    result=p.copy()
    for e,c in q.items(): result[e]=result.get(e,F(0))+s*c
    return {e:c for e,c in result.items() if c}
def inner(p,q):
    return sum((a*b*moment(*(x+y for x,y in zip(e,f))) for e,a in p.items() for f,b in q.items()),F(0))
def mult(p,axis):
    return {tuple(x+int(i==axis) for i,x in enumerate(e)):v for e,v in p.items()}
def casimir(p,axes):
    a,b=axes; c=3-a-b; result={}
    for e,v in p.items():
        i,j=e[a],e[b]
        result=add(result,{e:v*(i+j)*(i+j+2)})
        for axis,n in ((a,i),(b,j)):
            if n>=2:
                f=list(e); f[axis]-=2; result=add(result,{tuple(f):-v*n*(n-1)})
        if i*j:
            f=list(e); f[a]-=1; f[b]-=1; f[c]+=1; result=add(result,{tuple(f):-2*v*i*j})
    return result

def theta(J=3):
    exps=sorted(((i,j,k) for k in range(J+1) for i in range(J-k+1) for j in range(J-k+1)),key=lambda e:(sum(e),e))
    B=[]; norms=[]; h=[]; labels=[]
    for i,j,k in exps:
        p={(i,j,k):F(1)}
        for v,n in zip(B,norms):p=add(p,v,-inner(p,v)/n)
        n=inner(p,p); H=sum(p.values()); assert n>0 and H
        if H<0:p={e:-v for e,v in p.items()};H=-H
        a,b,c=i+k,j+k,i+j
        for axes,l in (((0,2),a),((1,2),b),((0,1),c)):
            assert not add(casimir(p,axes),p,-F(l*(l+2)))
        assert H**2/n==(a+1)*(b+1)*(c+1)
        B.append(p);norms.append(n);h.append(H);labels.append((a,b,c))
    counts=[];closed=[]
    for axis in (0,1):
        count=rows=0
        for j,p in enumerate(B):
            entries=[inner(q,mult(p,axis)) for q in B];assert min(entries)>=0
            count+=sum(e>0 for e in entries)
            if labels[j][axis]<J:
                assert sum(e*h[i]/norms[i]/h[j] for i,e in enumerate(entries))==1;rows+=1
        counts.append(count);closed.append(rows)
    assert len(B)==30 and counts==[68,68] and closed==[20,20]
    cycle=(2*moment(2,0,0),4*moment(1,1,1),4*moment(1,1,1)-2*moment(0,0,2));assert cycle==(F(1,2),F(1,4),F(-1,4))
    for q in (F(1,4),F(1,2),F(9,10)):assert q/4-(1+q)**2/16==-(1-q)**2/16<0
    print('theta',len(B),counts,closed,'sign cycle',cycle,flush=True)

def cube():
    Q=sp.Rational; eye=sp.eye(8); z=sp.zeros(8)
    def perm(p):
        m=sp.zeros(8)
        for j,bits in enumerate(product((0,1),repeat=3)):
            i=sum(bits[p[k]]*2**(2-k) for k in range(3));m[i,j]=1
        return m
    s12=perm((1,0,2)); s13=perm((2,1,0)); s23=perm((0,2,1));
    P=sum((perm(p) for p in permutations(range(3))),z)/6
    T=(eye+s12)/2; Pt=T-P; Ps=eye-T
    for p in (P,Pt,Ps):assert p*p==p and p==p.H
    assert (sp.trace(P),sp.trace(Pt),sp.trace(Ps))==(4,2,2)
    pauli=[sp.Matrix([[0,1],[1,0]])/2,sp.Matrix([[0,-sp.I],[sp.I,0]])/2,sp.diag(1,-1)/2]
    J=[[sp.kronecker_product(*(a if j==i else sp.eye(2) for j in range(3))) for a in pauli] for i in range(3)]
    def gens(indices):return [sum((J[i][a] for i in indices),z) for a in range(3)]
    def C(A,I,Jj):
        u,v=gens(I),gens(Jj)
        return sum((a*a for a in v),z)*A+A*sum((a*a for a in u),z)-2*sum((v[k]*A*u[k] for k in range(3)),z)
    def mixed(A):return C(A,(0,1),(2,))
    assert mixed(P)==Q(13,12)*P+Q(4,3)*Pt
    assert mixed(Pt)==Q(2,3)*P+Q(41,12)*Pt
    basis=[eye,s12,s13,s23,s12*s23]
    assert sp.Matrix.hstack(*(a.reshape(64,1) for a in basis)).rank()==5
    for a in basis:
        assert mixed(mixed(a))-Q(9,2)*mixed(a)+Q(45,16)*a==z
        for l,r in ((Ps,Ps),(Ps,T),(T,Ps)):assert mixed(l*a*r)==Q(3,4)*l*a*r
        assert mixed(Ps*a)==Ps*mixed(a) and mixed(a*Ps)==mixed(a)*Ps
    tree=[('000','100'),('000','010'),('000','001'),('100','110'),('100','101'),('010','011'),('011','111')]
    chords=[('111','101'),('111','110'),('001','011'),('010','110'),('001','101')]
    verts=[''.join(v) for v in product('01',repeat=3)]
    all_edges={frozenset((a,b)) for a in verts for b in verts if sum(x!=y for x,y in zip(a,b))==1}
    assert len(all_edges)==12 and {frozenset(e) for e in tree+chords}==all_edges
    patterns=[]
    for e in tree:
        comp={e[1]}
        while True:
            nxt=comp.union(*(set(t) for t in tree if t!=e and set(t)&comp))
            if nxt==comp:break
            comp=nxt
        assert e[0] not in comp
        patterns.append((tuple(i for i,(a,b) in enumerate(chords[:3]) if a in comp),tuple(i for i,(a,b) in enumerate(chords[:3]) if b in comp)))
    assert patterns==[((),(0,1)),((0,1),(2,)),((2,),()),((),(1,)),((),(0,)),((0,1),(2,)),((0,1),())]
    a,q,r=Q(2,3),Q(1,2),Q(1,3);B=Ps+q*T
    def S(X):return (5*a-r)*X/4-(a-r)*mixed(X)/3
    def full(X):return a**6*B*S(S(X))*B
    for X in basis:
        Y=a**3*X
        for I,Jj in patterns:
            count=len(I)+len(Jj)
            if count==1:Y=a*Y
            elif count==2:Y=Y+(q-1)*C(Y,I,Jj)/2
            elif count==3:Y=(5*a-r)*Y/4-(a-r)*C(Y,I,Jj)/3
            else:raise AssertionError
        assert Y==full(X)
    assert full(P)==a**6*q**2*((8*a*a+r*r)*P/9-4*(a*a-r*r)*Pt/9)
    eta=a**6*q**2*(a*a-r*r)/9
    assert sp.trace(Pt*full(P))/8==-eta==-Q(16,19683)
    gram=sp.Matrix([[sp.trace(X.H*Y) for Y in basis] for X in basis]); act=gram.inv()*sp.Matrix([[sp.trace(X.H*full(Y)) for Y in basis] for X in basis]);
    expected=[a**8,a**8*q,a**8*q,a**8*q*q,a**6*q*q*r*r]
    assert all(sp.trace(act**k)==sum(v**k for v in expected) for k in range(1,6))
    vals=[series(F(4),n) for n in range(1,5)]
    al=vals[1][0]/vals[0][1];ql=vals[2][0]/vals[0][1];rh=vals[3][1]/vals[0][0]
    assert al>rh; el=al**6*ql**2*(al**2-rh**2)/9
    bs=F(1,100000);assert 12*bs<el/2
    up=-el+12*bs;assert up<=-F(314604817,10**12)
    print('cube',patterns,'spectrum',expected,'cross',-eta,'Wilson upper',outward(up,12,True),flush=True)

def normalizers():
    def so3(t):
        total=term=F(1);j=0
        while True:
            q=t*F(2*j+1,2*(j+1)*(j+2));nxt=term*q
            if q<1 and nxt<=F(1,10**65)*total*(1-q):break
            total+=nxt;term=nxt;j+=1
        return div_interval((total,total+nxt/(1-q)),series(t))
    for t,expected in ((16,'3.041253539111'),(64,'2.864410065384')):
        t=F(t); lower=so3(t/2)[0]/so3(t)[1]
        assert lower>F(expected) and F(expected)**2>8
        print('SO3 beta',3*t/4,'strict lower',expected,flush=True)
    # exact dimension walk checks (not a Harnack theorem)
    def d(a,b):return (a+1)*(b+1)*(a+b+2)//2
    def nb(a,b):
        return [(x,y) for x,y in ((a+1,b),(a,b+1),(a-1,b+1),(a-1,b),(a,b-1),(a+1,b-1)) if x>=0 and y>=0]
    pmin=F(1);deg=0
    for a,b in product(range(9),repeat=2):
        ns=nb(a,b); probs=[F(d(*v),6*d(a,b)) for v in ns]
        assert sum(probs)==1;deg=max(deg,len(ns));pmin=min(pmin,*probs)
        for v,p in zip(ns,probs):assert (a,b) in nb(*v) and d(a,b)**2*p==d(*v)**2*F(d(a,b),6*d(*v))
    assert pmin==F(1,18) and deg==6
    print('SU3',81,'full rows, min',pmin,'max degree',deg,flush=True)

if __name__=='__main__':
    assert sys.argv[1:] in ([],['--guess']), 'usage: python3 replay_finite_transfer.py [--guess]'
    if not __debug__: raise RuntimeError('run without -O')
    use_guess='--guess' in sys.argv
    print('endpoint mode:', 'NumPy proposals with exact verification' if use_guess else 'fixed rational grid endpoints')
    for beta,J in ((1,4),(4,8),(16,12),(64,32)):plaquette(beta,J,use_guess)
    theta();cube();normalizers();print('ALL EXACT ASSERTIONS PASSED',flush=True)
