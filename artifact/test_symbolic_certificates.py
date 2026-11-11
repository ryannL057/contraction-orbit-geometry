"""Parameter-symbolic checks of the two-step SOS and angular Gram identities.

These verify identities and minor factorizations without sampling parameters.
Admissible parameterization, signs on its domain, equality classification and
global extension arguments must still be read in the corresponding proofs.
"""

import unittest
import sympy as sp
from test_angular_math import embedded_constraints


class SymbolicCertificates(unittest.TestCase):
    def test_two_step_sos_in_free_gram_entries(self):
        q=sp.symbols('q',positive=True)
        ex,ey,xx,xy,yy=sp.symbols('ex ey xx xy yy')
        gram=sp.Matrix([[1,ex,ey],[ex,xx,xy],[ey,xy,yy]])
        def sq(v):
            v=sp.Matrix(v)
            return (v.T*gram*v)[0]
        C0=xx-q*q
        C1=sq([0,-1,1])-q*q*xx
        C2=yy-q*q*sq([1,1,0])
        low=(sq([q/2,-sp.Rational(1,2),1])/q
             +(1-4*q*q)*sq([q/(1+2*q),1,0])/(4*q)-(C1+C2)/(2*q))
        high=(sq([q*q,-sp.Rational(1,2),1])/(2*q*q)
              -(C1+C2)/(4*q*q)-(4*q*q-1)*C0/(8*q*q))
        self.assertEqual(sp.factor(low-q*(1+q)/(1+2*q)-ey),0)
        self.assertEqual(sp.factor(high-q*q-sp.Rational(1,8)-ey),0)

    def check_gram(self,H,delta,weights,objective,constant,Q,t):
        D=sp.Matrix(delta)
        residual=D.T*H*D
        horizon=H.rows
        for w,C in zip(weights,embedded_constraints(Q,horizon)):
            residual-=w*sp.Matrix(C)
        # objective is the vector whose inner product with the last
        # actual state is subtracted with coefficient two.
        for i,value in enumerate(objective):
            residual[i,horizon+1]-=value
            residual[horizon+1,i]-=value
        for i in range(residual.rows):
            for j in range(residual.cols):
                if max(i,j)>=2:
                    self.assertEqual(sp.factor(residual[i,j]),0)
        self.assertEqual(sp.factor(residual[0,0]+2*t*residual[0,1]
                                   +Q*residual[1,1]-constant),0)

    def test_angular_two_identity_and_minors_symbolically(self):
        Q,t=sp.symbols('Q t',real=True)
        H=sp.Matrix([[1+2*t,-1],[-1,2]])
        self.check_gram(H,[[0,-1,1,0],[Q,-(2*t+1),0,1]],
                        [2*(Q+t),1,1],[2*Q,-(4*t+1)],
                        2*Q*(2*Q+3*t+1),Q,t)
        self.assertEqual(sp.factor(H.det()-(1+4*t)),0)

    def test_angular_three_identity_and_minors_symbolically(self):
        Q,t=sp.symbols('Q t',real=True)
        p,D=2*t+1,4*t*t+2*t+1-Q
        J,A=12*t*t+4*t+1-3*Q,Q+4*t+1
        G,alpha=Q*Q+2*Q*t-Q+4*t*t,2*Q*(3*t+1)
        H=sp.Matrix([[p*G,-G,0],[-G,p*A-2*(Q+t),-A],[0,-A,3*Q+6*t+1]])
        weights=[Q*Q*(3*Q-1)+2*Q*t*(5*Q-1)+12*Q*t*t+8*t**3,
                 G,2*(Q+t),2*(Q+2*t)*(Q+t),0,A]
        B=Q*(3*Q*Q+5*Q*t-2*Q+8*t*t+3*t+1)
        self.check_gram(H,[[0,-1,1,0,0],[Q,-p,0,1,0],[p*Q,-D,0,0,1]],
                        weights,[(Q+2*t)*alpha,-(Q+2*t)*J],
                        2*(Q+2*t)*B,Q,t)
        self.assertEqual(sp.factor(H[:2,:2].det()-G*D*A),0)
        self.assertEqual(sp.factor(H.det()-G*A*(Q+2*t)*J),0)


class StationaryNormalHypothesis(unittest.TestCase):
    """The generating construction needs Pi_k != 0, and the used ranges give it.

    Where Pi_k vanishes the final state is stationary in the rotation angle to
    first order, so every normal satisfies the stationarity condition and the
    normalization a = -Pi_k/|Pi_k| both divides by zero and selects nothing.
    That hypothesis does not follow from the wedge conditions of the multiplier
    lemma, so it is checked here on its own.
    """

    @staticmethod
    def pi(k, z):
        return sum(l*z**l for l in range(1, k+1))

    @staticmethod
    def p(j, z):
        return sum(z**l for l in range(1, j+1))

    def test_pi_three_vanishes_where_the_wedge_conditions_hold(self):
        z = (-1 + sp.I*sp.sqrt(2))/3
        self.assertEqual(sp.simplify(self.pi(3, z)), 0)
        self.assertEqual(sp.simplify(sp.Abs(z)**2), sp.Rational(1, 3))
        wedges = [sp.simplify(sp.im(sp.conjugate(self.p(m-1, z))*z**m))
                  for m in (2, 3)]
        self.assertEqual(wedges, [sp.sqrt(2)/9, -sp.sqrt(2)/27])
        for wedge in wedges:
            self.assertNotEqual(wedge, 0)

    def test_the_vanishing_parameters_lie_outside_the_stated_ranges(self):
        Q, t = sp.Rational(1, 3), sp.Rational(-1, 3)          # the z above
        t0 = (sp.sqrt(9*Q - 2) - 1)/6
        self.assertEqual(t0, 0)
        self.assertLess(t, t0)
        # Pi_2 vanishes at z = -1/2, which is t = -1/2, below the range's -1/4.
        w = sp.symbols('w')
        self.assertEqual(sorted(sp.solve(sp.Eq(self.pi(2, w), 0), w)),
                         [sp.Rational(-1, 2), 0])
        self.assertLess(sp.Rational(-1, 2), sp.Rational(-1, 4))

    def test_W2_is_bounded_below_on_its_range(self):
        Q = sp.symbols('Q', positive=True)
        t = sp.symbols('t', real=True)
        squared = Q*(4*Q + 4*t + 1)                            # W_2^2
        self.assertEqual(sp.diff(squared, t), 4*Q)             # increasing in t
        at_edge = squared.subs(t, sp.Rational(-1, 4))
        self.assertEqual(sp.simplify(at_edge - 4*Q**2), 0)

    def test_W3_is_bounded_below_on_its_range(self):
        Q = sp.symbols('Q', positive=True)
        t = sp.symbols('t', real=True)
        squared = Q*(9*Q**2 + 12*Q*t - 2*Q + 12*t**2 + 4*t + 1)  # W_3^2
        vertex = sp.solve(sp.Eq(sp.diff(squared, t), 0), t)[0]
        self.assertEqual(sp.simplify(vertex - (-Q/2 - sp.Rational(1, 6))), 0)
        t0 = (sp.sqrt(9*Q - 2) - 1)/6
        self.assertEqual(sp.simplify(t0 - vertex - (Q/2 + sp.sqrt(9*Q - 2)/6)), 0)
        at_t0 = sp.simplify(sp.expand(squared.subs(t, t0)))
        self.assertEqual(sp.simplify(at_t0 - Q**2*(1 + sp.sqrt(9*Q - 2))**2), 0)


if __name__=='__main__': unittest.main()
