# Селезнев Александр | РПО 25/2
import numpy as np
A = np.array([[1e-16,1.],[1.,1.]])
b = A @ np.ones(2)
def solve(pivot):
    m = np.column_stack((A,b))
    for k in range(len(b)):
        if pivot:
            i = k + np.argmax(abs(m[k:,k]))
            m[[k,i]] = m[[i,k]]
        if not m[k,k]:
            raise ValueError('Нулевой ведущий элемент')
        for i in range(k+1,len(b)):
            m[i] -= m[i,k]/m[k,k]*m[k]
    x = np.zeros(len(b))
    for i in reversed(range(len(b))):
        x[i] = (m[i,-1]-m[i,i+1:-1]@x[i+1:])/m[i,i]
    return x
for flag in (False,True):
    x = solve(flag)
    print(flag,x,'невязка',np.linalg.norm(A@x-b))
assert np.allclose(solve(True),np.linalg.solve(A,b))
