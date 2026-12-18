# Селезнев Александр | РПО 25/2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)
norm=lambda x:np.linalg.norm(x,np.inf)

def inspect(A):
    d=np.abs(A.diagonal())
    off=np.abs(A).sum(1)-d
    print('Диагональ | сумма вне диагонали | строгое преобладание')
    print(np.column_stack((d,off,d>off)))
    return max(abs(np.linalg.eigvals(np.eye(len(A))-A/A.diagonal()[:,None])))

def jacobi(A,b,eps,max_iter,x0=None):
    x=np.zeros(len(A)) if x0 is None else x0.copy()
    history=[]
    d=A.diagonal()
    if np.any(d==0): raise ValueError('Нулевая диагональ')
    for k in range(max_iter):
        y=x+(b-A@x)/d
        r,step=norm(A@y-b),norm(y-x)
        history.append((r,step))
        x=y
        if max(r,step)<eps:return x,np.array(history),'сошёлся'
        if r>1e90:return x,np.array(history),'рост невязки'
    return x,np.array(history),'лимит'

def graph(ax,h,label):
    ax.semilogy(h[:,0],label='Невязка '+label)
    ax.semilogy(h[:,1],'--',label='Шаг '+label)
    ax.set_xlabel('Итерация')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)

fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for n,(a,c) in zip([20,50],axes):
    h=1/(n+1)
    t=np.arange(1,n+1)*h
    A=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))/h**2
    print('Спектральный радиус',inspect(A))
    x,H,status=jacobi(A,np.ones(n),1e-8,30000)
    exact=t*(1-t)/2
    print('n | итерации | ошибка',n,len(H),norm(x-exact),status)
    a.plot(t,exact,label='Точно')
    a.scatter(t,x,facecolors='none',edgecolors='orange',label='Якоби')
    a.set(xlabel='x',ylabel='u',title=f'n={n}')
    a.legend()
    graph(c,H,str(n))
plt.savefig((Path(__file__).parent/'screens').joinpath('poisson.png'),dpi=140)
print('Строгое преобладание есть только на краях. Внутри равенство, но ρ=cos(π/(n+1))<1. С измельчением сетки ρ приближается к 1 и число шагов растёт.')
A=np.array([[1.,2,-3,1],[4,-1,1,2],[2,3,1,-1],[1,-2,3,5]])
b=np.array([5.,0,10,3])
fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
for ax,idx in zip(axes,[[0,1,2,3],[1,0,3,2],[1,2,0,3]]):
    C,d=A[idx],b[idx]
    print('Строки',np.array(idx)+1,'радиус',inspect(C))
    ax.set_title('Строки '+str(np.array(idx)+1))
    for label,v in [('0',np.zeros(4)),('1',np.ones(4)),('случ.',np.random.default_rng(0).normal(size=4))]:
        x,H,s=jacobi(C,d,1e-10,500,v)
        print(label,len(H),s,'невязка',H[-1,0],x)
        graph(ax,H,label)
plt.savefig((Path(__file__).parent/'screens').joinpath('rows.png'),dpi=140)
print('Предложенная перестановка 2,1,4,3 не обеспечивает преобладания. Радиус больше 1, наблюдается расходимость. Порядок 2,3,1,4 даёт радиус 0,692 и сходимость без строгого преобладания. Старт меняет начальную ошибку, а асимптотическую скорость определяет матрица итераций.')
