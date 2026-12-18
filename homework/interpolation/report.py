# Селезнев Александр | РПО 25/2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)

def linear_interp(x,y,t):
    j=np.clip(np.searchsorted(x,t),1,len(x)-1)
    return y[j-1]+(y[j]-y[j-1])*(t-x[j-1])/(x[j]-x[j-1])

def lagrange(x,y,t):
    result=np.zeros_like(t,dtype=float)
    for i,xi in enumerate(x):
        term=y[i]
        for j,xj in enumerate(x):
            if j!=i: term=term*(t-xj)/(xi-xj)
        result+=term
    return result

def plot(n,x,y,f=None):
    grid=np.linspace(x[0],x[-1],1001)
    assert np.allclose(linear_interp(x,y,grid),np.interp(grid,x,y))
    assert np.allclose(lagrange(x,y,x),y)
    plt.figure(figsize=(9,5),layout='constrained')
    plt.scatter(x,y,color='black',label='Узлы',zorder=4)
    if f: plt.plot(grid,f(grid),lw=4,color='lightgray',label='Эталон')
    for fun,label in [(linear_interp,'Линейная'),(lagrange,'Лагранж')]:
        line,=plt.plot(grid,fun(x,y,grid),label=label)
        if not f: plt.scatter(12,fun(x,y,12),color=line.get_color(),s=55)
    if not f: plt.scatter(12,23.1,marker='x',color='black',label='Контроль')
    plt.xlabel('x' if f else 'Час')
    plt.ylabel('y' if f else 'Температура, °C')
    plt.grid(alpha=.2)
    plt.legend()
    plt.savefig((Path(__file__).parent/'screens').joinpath(f'fig{n}.png'),dpi=150)
    plt.close()

def compare(n,x,y,t,f):
    plot(n,x,y,f)
    a,b=linear_interp(x,y,t),lagrange(x,y,t)
    print(n,'x | эталон | лин. | ошибка | Лагранж | ошибка')
    for row in zip(t,f(t),a,abs(a-f(t)),b,abs(b-f(t))):
        print(' '.join(f'{v:11.7f}' for v in row))
    return np.mean(abs(a-f(t))),np.mean(abs(b-f(t)))

e1,e2=compare(1,np.arange(7)*.5,np.array([1,1.649,2.718,4.482,7.389,12.182,20.086]),np.arange(.25,3,.5),np.exp)
print(f'По средней абсолютной ошибке Лагранж точнее в {e1/e2:.1f} раз. Для линейного метода граница exp(3)h²/8 при h=0.5 равна {np.exp(3)/32:.4f} плюс округление узлов. Ошибки укладываются в границу. Один шаг сам по себе не доказывает порядок сходимости.')
x=np.linspace(-2,2,9)
compare(2,x,abs(x),np.array([-1.75,-.75,-.25,.25,.75,1.75]),np.abs)
print('Излом совпал с узлом. Каждый отрезок графика уже прямой, поэтому линейный метод точен на всём интервале. Гладкий полином не воспроизводит скачок производной в нуле и колеблется около краёв.')
x=np.delete(np.arange(0.,24,2),6)
y=np.delete([15.2,14.1,13.5,14.8,17.2,20.5,23.1,24.,23.2,20.1,17.5,15.8],6)
plot(3,x,y)
print('3. Метод | °C | абсолютная ошибка | относительная ошибка')
for fun in (linear_interp,lagrange):
    z=fun(x,y,12)
    print(f'{fun.__name__} {z:.1f} {abs(z-23.1):.1f} {100*abs(z-23.1)/23.1:.1f}%')
for h in (3,7,13,19):
    print(f'{h} ч, линейная {linear_interp(x,y,h):.2f}, Лагранж {lagrange(x,y,h):.2f}')
print('При 12 ч Лагранж точнее. До округления его ошибка ненулевая. В середине дня полином учитывает плавный изгиб возле максимума. Линейная хорда занижает температуру. При 20 равноотстоящих узлах возрастает риск краевых колебаний и усиления шума. Без эталона в другие часы можно оценить только расхождение методов.')
