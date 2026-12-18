# Селезнев Александр | РПО 25/2
from math import exp, fsum, log2
import numpy as np

def rectangles(f,n,shift):
    return fsum(f((i+shift)/n) for i in range(n))/n

def trapezoid(f,n):
    return (rectangles(f,n,0)+rectangles(f,n,1))/2

print('13. Интеграл x² от 0 до 1 равен 1/3')
for name,shift in [('Левые',0),('Правые',1),('Средние',.5)]:
    errors=[]
    for n in (4,8):
        y=rectangles(lambda x:x*x,n,shift)
        err=abs(y-1/3)
        errors.append(err)
        print(f'{name} n={n}  I={y:.9f}  |E|={err:.9f}  δ={300*err:.6f}%')
    print(f'Наблюдаемый порядок {log2(errors[0]/errors[1]):.6f}')
print('14. Интеграл exp(x) от 0 до 1')
exact=exp(1)-1
a,b=[trapezoid(exp,n) for n in (4,8)]
r=b+(b-a)/3
for name,y in [('T4',a),('T8',b),('Рунге',r)]:
    print(f'{name}  I={y:.12f}  |E|={abs(y-exact):.12f}  δ={100*abs(y/exact-1):.8f}%')
print(f'E4/E8={abs((a-exact)/(b-exact)):.7f}')
assert abs(r-exact)<abs(b-exact)<abs(a-exact)
print('15. Сравнение квадратур и МНК')
mid=rectangles(exp,4,.5)
sim=(2*rectangles(exp,2,.5)+trapezoid(exp,2))/3
for name,y in [('Средние',mid),('Трапеции',a),('Симпсон',sim)]:
    print(f'{name}  I={y:.12f}  |E|={abs(y-exact):.12f}')
x=np.arange(4,dtype=float)
y=np.array([2.,3.,6.,11.])
X=np.vander(x,3,increasing=True)
G=X.T@X
b=X.T@y
c=np.linalg.solve(G,b)
res=y-X@c
print('Матрица и правая часть',G,b,sep='\n')
print('Коэффициенты',c,'Остатки',res,'SSE',res@res,sep='\n')
print('cond(X), cond(G)',np.linalg.cond(X),np.linalg.cond(G))
assert np.allclose(c,[2,0,1])
