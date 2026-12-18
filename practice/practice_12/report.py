# Селезнев Александр | РПО 25/2
import numpy as np
rng = np.random.default_rng(42)
x = np.linspace(-1,1,13)
t = np.linspace(-1,1,201)
def f(x):
    return 1-3*x+2*x*x
y = f(x)+rng.normal(0,.15,x.size)
for d in [1,2,5,12]:
    X = np.vander(x,d+1)
    c = np.linalg.lstsq(X,y,rcond=None)[0]
    rmse = lambda v: np.sqrt(np.mean(v**2))
    print(d,'обучение',rmse(X@c-y),'контроль',rmse(np.polyval(c,t)-f(t)),'cond',np.linalg.cond(X))
