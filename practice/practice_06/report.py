# Селезнев Александр | РПО 25/2
import numpy as np
from math import prod
x = np.array([0.,1.,2.,4.])
y = x**2 + 2*x + 1
def lagrange(t):
    return sum(y[i]*prod((t-x[j])/(x[i]-x[j]) for j in range(len(x)) if j!=i) for i in range(len(x)))
for t in [.5, 1.5, 3.]:
    a, b = np.interp(t,x,y), lagrange(t)
    true = (t+1)**2
    print(t, a, b, 'ошибки', abs(a-true), abs(b-true))
    assert np.isclose(b,true)
