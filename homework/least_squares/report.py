# Селезнев Александр | РПО 25/2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)

def least_squares_linear(x,y,w=None):
    if w is None: w=np.ones_like(x)
    xm,ym=[np.average(t,weights=w) for t in (x,y)]
    a=np.sum(w*(x-xm)*(y-ym))/np.sum(w*(x-xm)**2)
    return a,ym-a*xm

def metrics(y,p):
    return 1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),np.mean((y-p)**2)**.5

def axes(title,xlab='x'):
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    a.set(title=title,xlabel=xlab,ylabel='Наблюдение')
    b.set(title='Остатки',xlabel=xlab,ylabel='y − прогноз')
    b.axhline(0,color='gray',lw=1)
    return a,b

def finish(n):
    for ax in plt.gcf().axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    plt.savefig((Path(__file__).parent/'screens').joinpath(f'fig{n}.png'),dpi=150)
    plt.close()

rng=np.random.default_rng(3)
x=rng.uniform(0,10,25)
sigma=np.repeat([.5,3],[10,15])
y=4*x-1+np.r_[rng.normal(0,.5,10),rng.normal(0,3,15)]
a,b=axes('Точность измерений')
for group,marker in [(.5,'o'),(3,'^')]:
    m=sigma==group
    a.scatter(x[m],y[m],marker=marker,label=f'σ = {group}')
a.plot([0,10],[-1,39],'k--',label='Истина')
print('1. Метод | a | b | R² | RMSE\nИстина 4 -1')
for label,w in [('Обычный',np.ones(25)),('Взвешенный',1/sigma**2)]:
    k,c=least_squares_linear(x,y,w)
    assert np.allclose([k,c],np.polyfit(x,y,1,w=np.sqrt(w)))
    p=k*x+c
    print(label,*np.round([k,c,*metrics(y,p)],6))
    a.plot([0,10],[c,k*10+c],label=label)
    b.scatter(x,y-p,label=label,s=16)
    print('Стандартное отклонение остатков по группам',np.std((y-p)[:10]),np.std((y-p)[10:]))
finish(1)
print('При seed=3 оба коэффициента обычного МНК ближе к истине, что возможно на отдельной выборке. Взвешивание отдаёт точным точкам в 36 раз больший вес. Для независимых ошибок с нулевым средним и известными дисперсиями это уменьшает дисперсию оценок. Разброс во второй группе больше. Обычный метод минимизирует невзвешенный RMSE, поэтому по этому показателю он может выиграть.')
rng=np.random.default_rng(4)
x=rng.uniform(-3,3,50)
y=x**3-2*x**2+x+5+rng.normal(0,2,50)
a,b=axes('Выбор степени')
a.scatter(x,y,c='black',s=12,label='Данные')
grid=np.linspace(-3,3,401)
print('2. Степень | R² | RMSE | прогноз при 4 | коэффициенты. Истина при 4 равна 41.')
for d in range(1,6):
    f=np.poly1d(np.polyfit(x,y,d))
    print(d,*np.round([*metrics(y,f(x)),f(4)],5),np.round(f.c,4))
    a.plot(grid,f(grid),label=f'n = {d}')
    if d in [1,3,5]: b.scatter(x,y-f(x),s=14,label=f'n = {d}')
finish(2)
print('У прямой остатки систематически зависят от x. Кубический полином соответствует исходной функции и убирает основную закономерность. Пятая степень может подстроиться под шум и дать нестабильный прогноз вне интервала, например при 4. Для проверки переобучения нужны независимые данные, роста обучающего R² недостаточно.')
rng=np.random.default_rng(5)
x1,x2=rng.uniform(0,5,(2,100))
y=4+2*x1+3*x2+rng.normal(size=100)
X=np.column_stack([np.ones(100),x1,x2])
coef=np.linalg.solve(X.T@X,X.T@y)
ref=np.linalg.lstsq(X,y,rcond=None)[0]
assert np.allclose(coef,ref)
print('3. МНК | NumPy | Истина | абсолютная ошибка')
for v,r,t in zip(coef,ref,[4,2,3]): print(f'{v:.6f} {r:.6f} {t} {abs(v-t):.6f}')
p=X@coef
print('R², RMSE',*metrics(y,p))
a,b=axes('Множественная регрессия','Прогноз')
a.scatter(p,y,s=15,label='Измерения')
a.plot(sorted(p),sorted(p),'k--',label='Идеал')
b.scatter(p,y-p,label='Остатки',s=15)
finish(3)
print('Для второго признака нужна ещё одна колонка матрицы X. Модель линейна по коэффициентам, поэтому условие Xᵀ(y−Xβ)=0 сохраняется. Единицы задают свободный член. Без него плоскость прошла бы через начало координат и наклоны компенсировали бы сдвиг 4. Наблюдения близки к диагонали с разбросом порядка единицы.')
