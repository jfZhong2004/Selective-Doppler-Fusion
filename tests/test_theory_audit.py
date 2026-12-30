"""Independent deterministic identities / 独立确定性数学恒等式核验。"""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from src.fusion.selective import debiased_two_channel_matrices,unit_vectors

def test_single_angle_fourth_moment_identity():
    nodes,weights=hermgauss(80)
    weights=weights/np.sqrt(np.pi)
    u=np.array([1.,0.])
    for t in [.01,.15,.5]:
        h=unit_vectors(nodes*np.sqrt(2*t));y=h*np.exp(t/2)
        C=(np.einsum('ni,nj->nij',h,h)-(1-np.exp(-2*t))/2*np.eye(2))*np.exp(2*t)
        J=np.einsum('ni,j->nij',y,u)+np.einsum('i,nj->nij',u,y)-np.outer(u,u)-C
        EJ2=np.einsum('n,nij,njk->ik',weights,J,J)
        psi=np.expm1(4*t)/4-np.sinh(2*t)+np.sinh(t)
        gap=(1-np.exp(-t))**2*(np.exp(2*t)+1)
        np.testing.assert_allclose(EJ2,np.diag([psi-gap,psi]),atol=2e-13,rtol=1e-11)

def test_mean_noise_residual_decomposition():
    theta=np.linspace(-.2,.2,5);B=theta+np.array([.01,-.03,.02,.05,-.01]);t=.02
    gm,gd=.3,1.2;n=len(theta);U=unit_vectors(theta)
    a=debiased_two_channel_matrices(B,t);Y=a['Y'];delta=Y-U
    H=np.eye(n)-np.ones((n,n))/n;M=gm*np.ones((n,n))/n**2+gd*H
    lhs=Y.T@M@U-gm*a['Q_hat']-gd*a['G_d_hat']
    h=unit_vectors(B);C=(np.einsum('ni,nj->nij',h,h)-(1-np.exp(-2*t))/2*np.eye(2))*np.exp(2*t)
    J=np.einsum('ni,nj->nij',Y,U)+np.einsum('ni,nj->nij',U,Y)-np.einsum('ni,nj->nij',U,U)-C
    ai=gm*U.mean(axis=0)/n+gd*(U-U.mean(axis=0))
    Z=np.outer(delta.sum(axis=0),delta.sum(axis=0))-delta.T@delta
    rhs=(gm/n**2+(1-1/n)*gd)*J.sum(axis=0)-ai.T@delta+(gd-gm/n)*Z/n
    np.testing.assert_allclose(lhs,rhs,atol=1e-14)
