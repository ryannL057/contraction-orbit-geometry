"""Verify a fixed rational five-step witness; optional discovery is separate."""

import argparse
from fractions import Fraction as R
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE/'artifacts/rotation_counterexample_exact.json'


def verify(path=DEFAULT):
    import sympy as sp
    record = json.loads(Path(path).read_text())
    q, c = R(record['q']), R(record['c'])
    points = [list(map(R, row)) for row in record['future_points']]
    n, k = len(points[0]), len(points)
    assert (q, c, k) == (R(11,20), R(7,10), 5)
    assert n >= 2 and all(len(row)==n for row in points)
    assert record['horizon']==k
    zero = [R(0)]*n
    anchor = [R(-1)]+[R(0)]*(n-1)
    inputs, outputs = [anchor, zero]+points[:-1], [zero]+points
    slacks = []
    for i in range(k+1):
        for j in range(i+1, k+1):
            dx = sum((a-b)**2 for a,b in zip(inputs[i], inputs[j]))
            dy = sum((a-b)**2 for a,b in zip(outputs[i], outputs[j]))
            slack = q*q*dx-dy
            assert slack > 0, (i,j,slack)
            slacks.append({'pair': [i,j], 'squared_slack': str(slack)})
    scale = 10**15
    root = math.isqrt(51*scale**2)
    slo, shi = R(root,10*scale), R(root+1,10*scale)
    assert slo*slo < 1-c*c < shi*shi
    values = [-c*points[-1][0]-s*points[-1][1] for s in (slo,shi)]
    objective = (min(values),max(values))
    lower, upper = R(record['witness_lower']), R(record['rotation_upper'])
    assert objective[0] > lower > upper
    # tan(theta/2)=t maps [0,pi) to [0,infinity). Eliminate the
    # positive denominator and sqrt(1-c^2), then use exact root counts.
    t = sp.symbols('t', real=True)
    sq, sc, su = map(lambda x: sp.Rational(x.numerator,x.denominator), (q,c,upper))
    den = (1+t*t)**k
    real = sp.Integer(0)
    imag = sp.Integer(0)
    for j in range(1,k+1):
        z = sp.expand((1-t*t+2*sp.I*t)**j)
        real += sq**j*sp.re(z)*(1+t*t)**(k-j)
        imag += sq**j*sp.im(z)*(1+t*t)**(k-j)
    a = sp.Poly(sp.expand(su*den+sc*real),t)
    b = sp.Poly(sp.expand(a.as_expr()**2-(1-sc*sc)*imag**2),t)
    for polynomial in (a,b):
        assert polynomial.eval(0)>0
        assert polynomial.count_roots(0,sp.oo)==0
    endpoint = -sc*sum((-sq)**j for j in range(1,k+1))
    assert endpoint < su
    return {'verified': True, 'q':str(q), 'c':str(c), 'horizon':k,
            'coordinate_dimension':n, 'all_pairwise_slacks':slacks,
            'minimum_squared_slack': str(min(R(row['squared_slack']) for row in slacks)),
            'objective_interval':list(map(str,objective)),
            'witness_lower':str(lower), 'rotation_upper':str(upper),
            'separation_lower':str(lower-upper),
            'positive_polynomial_degrees':[a.degree(),b.degree()]}


def discover(path):
    # This branch is never called by verification or the theory-only runner.
    from rotation_extremality import search
    value, flat, _ = search(0.55*(1-1e-7),0.7,5,restarts=4,seed=0)
    if flat is None:
        raise RuntimeError('No discovery candidate')
    record = {'q':'11/20','c':'7/10', 'horizon':5,
              'future_points':[[str(R(format(v,'.12f'))) for v in row]
                               for row in flat.reshape(5,7)],
              'witness_lower':'51279/100000', 'rotation_upper':'243911/500000',
              'provenance':'Fixed case q=0.55,c=0.7,k=5; rediscovered with seed 0, '
                           'four starts at q*(1-1e-7), rounded to exact 12-decimal coordinates. '
                           'The historical summary did not store coordinates.',
              'search_value_not_a_certificate':value}
    Path(path).write_text(json.dumps(record,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--certificate',type=Path,default=DEFAULT)
    parser.add_argument('--discover',action='store_true')
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if args.discover:
        if args.certificate.exists():
            raise SystemExit('Discovery refuses to overwrite an existing certificate')
        discover(args.certificate)
    result=verify(args.certificate)
    if args.report:
        args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items()
                      if key not in ('all_pairwise_slacks','objective_interval')},indent=2))


if __name__=='__main__':
    main()
