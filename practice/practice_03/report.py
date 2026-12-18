# Селезнев Александр | РПО 25/2
from math import sqrt
for x in [1., 1e4, 1e8, 1e12, 1e16]:
    direct = sqrt(x+1) - sqrt(x)
    stable = 1 / (sqrt(x+1) + sqrt(x))
    print(x, direct, stable, 'расхождение', abs(direct/stable-1))
    assert stable > 0
