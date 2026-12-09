#!/usr/bin/env python3
"""Independent exact and numerical regression tests; not formal proofs."""
import argparse, json, math, traceback
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.integrate import solve_ivp, quad
from scipy.special import ellipj, ellipk
import sympy as s
import mpmath as mp
CHECKS=[]
def check(group):
    def register(f): CHECKS.append((group,f)); return f
    return register
def exact(expr):
    z=s.simplify(s.expand(expr)); assert z==0, z
    return 0.0
def near(a,b,tol=1e-8):
    e=float(np.max(np.abs(np.asarray(a)-np.asarray(b)))); assert np.isfinite(e) and e<=tol,(e,tol,a,b); return e

def flow(q,E,L,rtol=2e-11):
    return solve_ivp(lambda t,y:(np.array([[0.,1.],[-E-q(t),0.]])@y.reshape(2,2)).ravel(),[0,L],np.eye(2).ravel(),rtol=rtol,atol=rtol/20,method='DOP853').y[:,-1].reshape(2,2)
@check('Monodromie und Floquet')
def free_frame():
    errors=[]
    for E in [-4.,-1.,0.,.25,1.,9.]:
        L=1.7; A=np.array([[0.,1.],[-E,0.]]); M=flow(lambda t:0,E,L)
        errors.extend([near(M,la.expm(L*A),2e-8),near(np.linalg.det(M),1,2e-9)])
    return max(errors)
@check('Monodromie und Floquet')
def periodic_composition():
    q=lambda t:.3*np.cos(2*np.pi*t); M=flow(q,1.3,1); M2=flow(q,1.3,2)
    return max(near(M2,M@M),near(np.linalg.det(M),1))
@check('Kovarianz und Reinheit')
def covariance():
    rng=np.random.default_rng(20261207); errors=[]; J=np.array([[0.,1.],[-1.,0.]])
    for t in [.03,.4,1.7,3.1]:
        A=rng.normal(size=(2,2)); A=A@A.T+np.eye(2); A/=np.sqrt(np.linalg.det(A)); B=la.sqrtm(A); M=B@np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])@la.inv(B); C=A/2
        errors.extend([near(M@C@M.T,C),near(np.linalg.det(C),.25),near((2*C@J)@(2*C@J),-np.eye(2))]); assert np.linalg.eigvalsh(C).min()>0
    return max(errors)
@check('Kovarianz und Reinheit')
def covariance_obstructions():
    a,b,c=s.symbols('a b c',real=True); C=s.Matrix([[a,b],[b,c]])
    for M in [s.diag(2,s.Rational(1,2)),s.Matrix([[1,1],[0,1]])]:
        sols=s.solve(list(M*C*M.T-C),(a,b,c),dict=True); assert sols
        for sol in sols: assert s.simplify(C.det().subs(sol))==0 or s.simplify(C.det().subs(sol))==-b**2
    return 0.
@check('Hill-Spektrum')
def free_band_gap_edges():
    for E in [-2.,-.3]: assert abs(np.trace(flow(lambda t:0,E,1)))>2
    for E in [.2,1.,4.]: assert abs(np.trace(flow(lambda t:0,E,1)))<2
    return near(flow(lambda t:0,np.pi**2,1),-np.eye(2),2e-9)
@check('Finite-Gap / GLT')
def lame_band_edges():
    k2=.4; L=2*ellipk(k2); q=lambda t:-2*k2*ellipj(t,k2)[0]**2
    errs=[]
    for E in [k2,1,1+k2]: errs.append(near(abs(np.trace(flow(q,E,L))),2,2e-8))
    assert abs(np.trace(flow(q,.1,L)))>2 and abs(np.trace(flow(q,1.2,L)))>2
    assert abs(np.trace(flow(q,.7,L)))<2 and abs(np.trace(flow(q,2.2,L)))<2
    return max(errs)
@check('Analytische Spektralfaktorisierung')
def factorization():
    x=s.symbols('x'); R=(x+3)*(x+2)*(x+1); D=(x-1)*(x-4); Q=R*D**2
    assert s.cancel(Q/D**2)==s.expand(R) or s.expand(s.cancel(Q/D**2)-R)==0
    for a in [-3,-2,-1]: assert s.diff(Q,x).subs(x,a)!=0
    for a in [1,4]: assert Q.subs(x,a)==s.diff(Q,x).subs(x,a)==0 and s.diff(Q,x,2).subs(x,a)!=0
    return exact(Q-R*D**2)
@check('Analytische Spektralfaktorisierung')
def free_entire_factor():
    mp.mp.dps=70; errors=[]
    for E in [mp.mpf('0'),mp.mpf('1e-40'),mp.pi**2+mp.mpf('1e-25'),mp.mpc(3,2),mp.mpf(-4)]:
        z=mp.sqrt(E); D=1 if E==0 else mp.sin(z)/z; delta=2*mp.cos(z); err=abs(delta**2-4+4*E*D**2); assert err<mp.mpf('1e-60'); errors.append(float(err))
    return max(errors)
@check('Stationäre KdV / Lax / Burchnall-Chaundy')
def stationary_lax():
    x,E=s.symbols('x E'); q=s.Function('q')(x); p=s.Function('p')(x); y=s.Function('y')(x); L=lambda f:-s.diff(f,x,2)-q*f; A=lambda f:s.diff(L(f),x)+p*s.diff(f,x)-s.diff(p,x)*f/2
    comm=s.expand(L(A(y))-A(L(y)))
    # With p = -q/2 + constant, the first-order term cancels and remaining scalar is stationary KdV.
    c=s.symbols('c'); comm=s.expand(comm.subs(p,-q/2+c).doit()); expected=(-s.diff(q,x,3)/4-3*q*s.diff(q,x)/2+c*s.diff(q,x))*y
    exact(comm-expected)
    P=E+p; R=(E+q)*P**2+P*s.diff(P,x,2)/2-s.diff(P,x)**2/4
    return exact(s.diff(R,x)-P*(s.diff(P,x,3)+4*(E+q)*s.diff(P,x)+2*s.diff(q,x)*P)/2)
@check('Burchnall-Chaundy Quadratidentität')
def square_on_eigenframe():
    E,q,P,G,J=s.symbols('E q P G J'); B=s.Matrix([[-G/2,P],[-(E+q)*P-J/2,G/2]])
    R=(E+q)*P**2+P*J/2-G**2/4
    for z in B**2+R*s.eye(2): exact(z)
    return 0.
@check('Resolventen und Green-Funktionen')
def green_free():
    a=1.7; G=lambda x:np.exp(-a*abs(x))/(2*a); err=near(quad(G,-np.inf,np.inf)[0],1/a**2)
    # (-d²+a²) inverse on an exponential-polynomial test function by convolution.
    f=lambda x:np.exp(-x*x); source=lambda x:(a*a+2-4*x*x)*f(x)
    for x in [-2.,0.,1.3]: err=max(err,near(quad(lambda y:G(x-y)*source(y),-np.inf,x)[0]+quad(lambda y:G(x-y)*source(y),x,np.inf)[0],f(x)))
    return err
@check('Hilbertraum / Selbstadjungiertheit / Graphnorm')
def fourier_operator():
    n=15; k=np.arange(-n,n+1); H=np.diag(k*k).astype(complex); H+=np.diag(np.ones(2*n)*.2,1)+np.diag(np.ones(2*n)*.2,-1)
    I=np.eye(len(k)); Z=la.inv(H-1j*I); W=la.inv(H+1j*I); C=I+2j*Z
    return max(near(H,H.conj().T),near(Z.conj().T,W),near(C.conj().T@C,I),near((H-1j*I)@Z,I),near(Z@W,W@Z))
@check('Gemeinsame Spektralmasse / Borelscher Kalkül')
def joint_measure():
    rng=np.random.default_rng(19); U=la.qr(rng.normal(size=(12,12)))[0]; E=np.linspace(0,4,12); R=(E+1)*(E+2)*(E+3); A=np.sqrt(R)*np.where(np.arange(12)%2,1,-1); H=(U*E)@U.T; B=(U*A)@U.T; I=np.eye(12)
    P=lambda m:(U*m)@U.T; m=E<=2; n=A>0
    return max(near(H@B,B@H),near(B@B,(H+I)@(H+2*I)@(H+3*I),1e-10),near(P(m)@P(n),P(m&n)),near(P(m)+P(~m),I),near(P(m)@P(m),P(m)))

def curve_data(edges,theta):
    edges=np.asarray(edges,float); assert len(edges)>=3 and len(edges)%2==1 and np.all(np.diff(edges)>0); a=edges[1::2]; b=edges[2::2]; rad=(b-a)/2; mu=(a+b)/2+rad*np.cos(theta); m=len(a)
    S=np.array([np.prod(mu[i]-np.delete(edges,[2*i+1,2*i+2])) for i in range(m)])
    d=np.array([np.prod(mu[i]-np.delete(mu,i)) for i in range(m)]); assert min(S)>0 and min(abs(d))>0
    nu=rad*np.sin(theta)*np.sqrt(S); v=2*np.sqrt(S)/d; return mu,nu,v

def inverse_trial(edges):
    edges=np.array(edges,float); m=(len(edges)-1)//2; theta0=np.linspace(.2,2.3,m); R=np.poly(edges)
    def rhs(t,y): return curve_data(edges,y)[2]
    sol=solve_ivp(rhs,[-0.,2.],theta0,rtol=2e-12,atol=2e-13,dense_output=True,method='DOP853'); assert sol.success
    err=0.
    for t in np.linspace(.1,1.9,11):
        mu,nu,v=curve_data(edges,sol.sol(t)); P=np.poly(mu); q=2*sum(mu)-sum(edges)
        for i in range(m): err=max(err,near(nu[i]**2,-np.prod(mu[i]-edges),2e-8))
        # Exact analytic first and second time jets of the moving roots.
        d=np.array([np.prod(mu[i]-np.delete(mu,i)) for i in range(m)]); mud=-2*nu/d; Rp=np.polyval(np.polyder(R),mu); nud=Rp/d
        dd=np.array([d[i]*sum((mud[i]-mud[j])/(mu[i]-mu[j]) for j in range(m) if j!=i) for i in range(m)])
        mudd=-2*nud/d+2*nu*dd/d**2
        G=np.zeros(m+1); J=np.zeros(m+1)
        for i in range(m):
            f=np.atleast_1d(np.poly(np.delete(mu,i))); G[-len(f):]-=mud[i]*f; J[-len(f):]-=mudd[i]*f
            for j in range(m):
                if i!=j:
                    f=np.atleast_1d(np.poly(np.delete(mu,[i,j]))); J[-len(f):]+=mud[i]*mud[j]*f
        for E in [edges[0]-.1,edges[-1]+.3,0.]:
            p,g,j=np.polyval(P,E),np.polyval(G,E),np.polyval(J,E); inv=(E+q)*p*p+p*j/2-g*g/4
            err=max(err,near(inv,np.polyval(R,E),2e-7))
        dt=1e-5; deriv=(curve_data(edges,sol.sol(t+dt))[0]-curve_data(edges,sol.sol(t-dt))[0])/(2*dt); err=max(err,near(deriv,mud,2e-7))
    return err
@check('Inverse Spektralrekonstruktion / Dubrovin')
def genus_one(): return inverse_trial([-.8,-.4,.1])
@check('Inverse Spektralrekonstruktion / Dubrovin')
def genus_two(): return inverse_trial([-2,-1.5,-1,-.5,.1])
@check('Inverse Spektralrekonstruktion / Dubrovin')
def genus_three(): return inverse_trial([-3,-2.5,-2,-1.6,-1.2,-.8,-.4])
@check('Inverse Spektralrekonstruktion / Periodizität')
def winding_one_gap():
    e=[.4,1,1.4]; theta0=.7; L=quad(lambda z:1/curve_data(e,[z])[2][0],theta0,theta0+2*np.pi,epsabs=1e-12)[0]
    sol=solve_ivp(lambda t,z:curve_data(e,z)[2],[0,L],[theta0],rtol=1e-12,atol=1e-13,method='DOP853'); return near(sol.y[0,-1],theta0+2*np.pi,1e-9)
@check('Inverse Spektralrekonstruktion / Randfälle')
def branch_points():
    e=[-2.,-1.5,-1.,-.5,.1]; mu,nu,v=curve_data(e,[0.,np.pi]); assert min(abs(v))>0
    return near(nu,[0,0],1e-14)
@check('Inverse Spektralrekonstruktion / Gegenbeispiele')
def invalid_divisors():
    for e in [[0,1,1],[0,1,2,2,3]]:
        try: curve_data(e,np.zeros((len(e)-1)//2))
        except AssertionError: continue
        raise AssertionError('Degenerate curve accepted')
    return 0.
@check('FHT-Anschluss / UV-Moden')
def uv_covariance():
    errs=[]
    for k in [1.,10.,100.,1000.]:
        C=np.diag([1/(2*k),k/2]); M=flow(lambda t:0,k*k,min(1,10/k)); errs.extend([near(M@C@M.T,C,2e-6),near(np.linalg.det(C),.25)])
    return max(errs)
@check('EBP-Anschluss / Antwortvariation')
def response_variation():
    E=.7; L=1.2; A=np.array([[0,1],[-E,0.]])
    d=np.array([[0,0],[-1,0.]])
    ref=la.expm_frechet(L*A,L*d,compute_expm=False); h=1e-5
    return near((flow(lambda t:h,E,L)-flow(lambda t:-h,E,L))/(2*h),ref,2e-8)

@check('Weyl-Folgen / Ganzgeradenspektrum')
def weyl_sequence():
    # Gaussian cutoff of a free plane wave, exact norm ratio from Gaussian moments.
    x,k,N=s.symbols('x k N', real=True); f=s.exp(-x*x/(2*N*N)); residual=-s.diff(f,x,2)-2*s.I*k*s.diff(f,x)
    ratio=s.simplify((s.expand(residual*s.conjugate(residual)/f**2)).subs(x**4,3*N**4/4).subs(x**2,N**2/2))
    exact(ratio-(2*k*k/N**2+s.Rational(3,4)/N**4))
    assert float(ratio.subs({k:1,N:32}))<float(ratio.subs({k:1,N:16}))
    return 0.
@check('Infrarot / radiale Kovarianzintegrabilität')
def infrared_integral():
    # Free pure covariance diverges as 1/k but its three-dimensional radial integral is finite.
    return near(quad(lambda k:k/2,0,1)[0],.25)
@check('Inverse Rekonstruktion / tatsächliche Monodromie')
def reconstructed_monodromy():
    edges=np.array([-.9,-.5,-.1]); start=.8
    L=quad(lambda z:1/curve_data(edges,[z])[2][0],start,start+2*np.pi,epsabs=1e-12)[0]
    sol=solve_ivp(lambda t,z:curve_data(edges,z)[2],[0,L],[start],dense_output=True,rtol=2e-12,atol=1e-13,method='DOP853'); assert sol.success
    q=lambda t:2*sum(curve_data(edges,sol.sol(t))[0])-sum(edges)
    err=near(q(0),q(L),1e-9)
    for E,band in [(-1.1,False),(-.7,True),(-.3,False),(.2,True),(2.,True)]:
        M=flow(q,E,L); trace=abs(np.trace(M)); assert (trace<2)==band,(E,trace)
        if E>0:
            mu,nu,_=curve_data(edges,[start]); P=E-mu[0]; G=2*nu[0]; J=2*np.polyval(np.polyder(np.poly(edges)),mu)[0] # P''=2 R'(mu)
            U=(E+q(0))*P+J/2; Q=np.array([[U,-G/2],[-G/2,P]])
            err=max(err,near(M.T@Q@M,Q,2e-8)); assert np.linalg.eigvalsh(Q).min()>0
    return err
@check('Graphnorm / höhere Regularität')
def graphnorm_cutoff():
    # Fourier truncation for the free circle model, including higher graph norms.
    k=np.arange(-256,257,dtype=float); f=np.exp(-k*k/100); previous=float('inf')
    for N in [5,10,20,60]:
        tail=f*(abs(k)>N); err=float(np.linalg.norm((1+k**4)*tail)); assert err<previous; previous=err
    assert previous<.01
    return previous

@check('Inverse Spektralrekonstruktion / Genus null')
def genus_zero():
    E,e0=s.symbols('E e0'); q=-e0; P=s.Integer(1)
    return exact((E+q)*P**2-(E-e0))
@check('Inverse Spektralrekonstruktion / Hermite-Jets')
def hermite_jet():
    E=s.symbols('E'); mu=[s.Rational(-3,2),s.Rational(-1,2),s.Rational(1,2)]; vals=[2,-1,4]; P=s.prod(E-x for x in mu)
    G=s.interpolate(list(zip(mu,vals)),E)
    for a,v in zip(mu,vals): assert G.subs(E,a)==v
    # Interpolation of value and derivative data is unique in degree < 2m.
    M=s.Matrix([[s.diff(E**j,E,k).subs(E,a) for j in range(2*len(mu))] for a in mu for k in [0,1]])
    assert M.det()!=0
    Q=s.expand(P**2)
    for a in mu: assert Q.subs(E,a)==s.diff(Q,E).subs(E,a)==0
    return 0.
@check('Inverse Spektralrekonstruktion / globale Eindeutigkeit')
def flow_reverse():
    e=[-3.,-2.5,-2.,-1.6,-1.2,-.8,-.4]; t0=np.array([.2,1.1,2.4]); f=lambda t,z:curve_data(e,z)[2]
    a=solve_ivp(f,[0,5],t0,rtol=1e-12,atol=1e-13,method='DOP853'); assert a.success
    b=solve_ivp(f,[5,0],a.y[:,-1],rtol=1e-12,atol=1e-13,method='DOP853'); assert b.success
    return near(b.y[:,-1],t0,2e-9)
@check('Kovarianz / offene Kanten und Resonanz')
def covariance_edges():
    # Constant potential: E=0 is a Jordan edge; positive scalar resonances admit covariances.
    L=1.0; M=flow(lambda t:0,0,L); err=near(M,np.array([[1,1],[0,1]]))
    assert abs(M[0,1])>.5
    for n in [1,2,3]: err=max(err,near(flow(lambda t:0,(n*np.pi)**2,L),(-1)**n*np.eye(2),2e-9))
    return err
@check('Spektrale Admissibilität / Verschiebung')
def shift_spectrum():
    # One-gap Lamé with all finite endpoints negative, hence no positive gaps.
    k2=.4; L=2*ellipk(k2); shift=1.7; q=lambda t:shift-2*k2*ellipj(t,k2)[0]**2
    e0,e1,e2=np.array([k2,1,1+k2])-shift; assert e2<0
    err=max(near(abs(np.trace(flow(q,e,L))),2,2e-8) for e in [e0,e1,e2]); assert abs(np.trace(flow(q,(e1+e2)/2,L)))>2
    for E in np.linspace(.05,5,20): assert abs(np.trace(flow(q,E,L)))<=2+1e-8
    return err

def main():
    p=argparse.ArgumentParser();p.add_argument('--json',default='sap-python-report.json');a=p.parse_args(); rows=[]
    for group,f in CHECKS:
        try: residual=f(); row={'group':group,'test':f.__name__,'status':'PASS','max_residual':residual}
        except Exception as e: row={'group':group,'test':f.__name__,'status':'FAIL','error':str(e),'traceback':traceback.format_exc()}
        rows.append(row);print(row['status'],group,f.__name__,row.get('max_residual',row.get('error')))
    passed=sum(r['status']=='PASS' for r in rows); report={'passed':passed,'total':len(rows),'scope':'Independent regression tests, not formal proofs; finite-dimensional models are not whole-line operator proofs.','checks':rows}
    Path(a.json).write_text(json.dumps(report,indent=2)); print(f'{passed}/{len(rows)} tests passed'); return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
