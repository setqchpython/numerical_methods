# Селезнев Александр | РПО 25/2
from math import cos,sin
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)

def newton(f,df,x,eps=1e-10):
    H=[]
    for i in range(60):
        if not df(x):return None,H
        y=x-f(x)/df(x)
        H.append((i+1,x,df(x),y-x,y,f(y)))
        if abs(f(y))<=eps:return y,H
        x=y
    return None,H

def secant(f,a,b,eps=1e-10):
    H=[]
    for i in range(60):
        if f(a)==f(b):return None,H
        x=b-f(b)*(b-a)/(f(b)-f(a))
        H.append((i+1,a,b,x,f(x)))
        if abs(f(x))<=eps:return x,H
        a,b=b,x
    return None,H

def bisect(f,a,b,eps=1e-10):
    assert f(a)*f(b)<0
    H=[]
    for k in range(100):
        x=(a+b)/2
        H.append((k+1,a,b,x,f(x)))
        if abs(f(x))<=eps and (b-a)/2<=eps:return x,H
        if f(a)*f(x)<0:b=x
        else:a=x
    raise ArithmeticError()

def run(f,df,a,b):
    print('Знаки',f(a),f(b))
    rows=[]
    for method,(x,h) in [('Бисекция',bisect(f,a,b)),('Ньютон',newton(f,df,a)),('Секущие',secant(f,a,b))]:
        print(method)
        for row in h:print(*row)
        rows.append((method,x,len(h)))
    print('Метод | корень | шаги')
    for row in rows:print(*row)
    print('Отношение шагов бисекции к Ньютону',rows[0][2]/rows[1][2], 'размах корней',np.ptp([r[1] for r in rows]))
run(lambda x:x**3-2*x-5,lambda x:3*x*x-2,2,3)
g=lambda x:x**3-2*x+2
dg=lambda x:3*x*x-2
X=np.linspace(-3,3,401)
plt.plot(X,g(X))
plt.grid()
plt.axhline(0,color='k')
plt.savefig((Path(__file__).parent/'screens').joinpath('cubic.png'))
x,H=newton(g,dg,0)
print('Старт 0',x,len(H))
for row in H: print(*row)
run(g,dg,-2,-1)
print('Обе стационарные точки выше оси, корень один. Из нуля получаем цикл 0,1,0 с производными −2 и 1. Причина в ходе касательных, деления на нуль нет.')
for k in [.5,1,2,5]:
    f=lambda x:cos(x)-k*x
    df=lambda x:-sin(x)-k
    if k==.5:
        run(f,df,0,2)
        ref=bisect(f,0,2,1e-15)[0]
        for eps in [1e-4,1e-8,1e-12]:
            r,h=newton(f,df,1,eps)
            print('Допуск, итерации, ошибка',eps,len(h),abs(r-ref))
    r,h=newton(f,df,1)
    print('k, корень, шаги со старта 1',k,r,len(h))
print('При росте k наклон по модулю увеличивается, корень приближается к нулю. Число шагов зависит и от старта. Квадратичная сходимость вблизи простого корня примерно удваивает число верных цифр за шаг.')
