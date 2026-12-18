# Селезнев Александр | РПО 25/2
from math import log, log1p
from decimal import Decimal as D, getcontext
getcontext().prec = 55
for power in [3, 8, 12, 16]:
    t = D(10) ** (-power)
    x = 1 + t
    exact = float(x.ln())
    k = 1 / abs(exact)
    naive, stable = log(1 + float(t)), log1p(float(t))
    print(t, 'κ(x)', k, 'ошибки', abs(naive-exact), abs(stable-exact))
    assert abs(stable-exact) < 1e-14 * exact
