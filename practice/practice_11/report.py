# Селезнев Александр | РПО 25/2
import numpy as np
def f(x):
    return 1/(1+25*x*x)
t = np.linspace(-1,1,1001)
for n in [5,11,17]:
    for x in [np.linspace(-1,1,n),np.cos(np.pi*(2*np.arange(n)+1)/(2*n))]:
        y = np.zeros_like(t)
        for i,xi in enumerate(x):
            z = np.delete(x,i)
            y += f(xi)*np.prod((t[:,None]-z)/(xi-z),axis=1)
        err = abs(y-f(t))
        print(n,'равномерная' if x[0]<0 else 'Чебышёв',err.max(),t[np.argmax(err)])
        assert np.isfinite(y).all()
