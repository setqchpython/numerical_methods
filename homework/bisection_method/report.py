# Селезнев Александр | РПО 25/2
import numpy as np
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)
import matplotlib.pyplot as plt

def bisection(f,a,b,eps,max_iter=200):
    if f(a)*f(b)>0:raise ValueError('Нет смены знака')
    log=[]
    for k in range(1,max_iter+1):
        c=(a+b)/2
        log.append((k,a,b,c,f(c),b-a))
        if f(c)==0:return c,log
        if f(c)*f(a)<0:b=c
        else:a=c
        if b-a<eps and abs(f((a+b)/2))<eps:return (a+b)/2,log
    raise ArithmeticError('Лимит')
f=lambda x:x**3-2*x-5
print('Границы',f(2),f(3))
x,H=bisection(f,2,3,1e-6)
print('k a b c f(c) длина до шага')
for row in H:print(*row)
print('Корень',x,'невязка',abs(f(x)))
print('После 20 делений длина 2⁻²⁰ < 10⁻⁶, что совпадает с округлением log₂(10⁶) вверх. Для ограничения невязки проверяю ещё и значение функции.')
g=lambda x:x**3-4*x
for t in np.arange(-3,3.01,.5):print(t,g(t))
print('Интервал | результат | точный | ошибка | шаги')
for t in (-2,0,2):
    a,b=t-.5,t+.5
    x,h=bisection(g,a,b,1e-8)
    print((a,b),x,t,abs(x-t),len(h))
print('Все корни в серединах своих интервалов, нужен один шаг. На всём отрезке получим только',bisection(g,-3,3,1e-8)[0])
f=lambda x:np.exp(x)-3*x
print('Границы',f(0),f(1))
E=10.**(-np.arange(2,11,2))
N=[]
print('Точность | шаги | длина | невязка | оценка')
for e in E:
    x,h=bisection(f,0,1,e)
    N.append(len(h))
    print(e,len(h),h[-1][-1]/2,abs(f(x)),int(np.ceil(np.log2(1/e))))
plt.semilogx(E,N,'o-')
plt.xlabel('Допуск')
plt.ylabel('Число итераций')
plt.grid()
plt.savefig((Path(__file__).parent/'screens').joinpath('steps.png'))
print('Уменьшение допуска в 100 раз добавляет log₂(100)≈6,64 шага. При непрерывности и смене знака корень остаётся в интервале, но длина уменьшается лишь вдвое за шаг.')
