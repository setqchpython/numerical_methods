# Селезнев Александр | РПО 25/2
import numpy as np
x = np.arange(9.)
X = np.column_stack((x, np.ones_like(x)))
for index in [None, 4, 8]:
    y = 2*x + 1
    if index is not None:
        y[index] += 12
    a,b = np.linalg.lstsq(X,y,rcond=None)[0]
    err = y - (a*x+b)
    print(index, 'наклон', a, 'сдвиг', b, 'RMSE', np.sqrt(np.mean(err**2)))
    assert np.allclose(X.T@err,0)
