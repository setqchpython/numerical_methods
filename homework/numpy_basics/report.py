# Селезнев Александр | РПО 25/2
import numpy as np
from decimal import Decimal as D

def task1():
    a=np.arange(60).reshape(3,4,5)
    print(a.shape,a.ndim,a.size,a.dtype,a.strides,a.flags.c_contiguous)
    print('3·4·5=60. Смещения осей в байтах соответствуют 20, 5 и 1 элементу.')
def task2():
    a=np.array([1,2,3,4])
    b=np.array([1,2,3],dtype=np.int8)
    for t in (a,a/2,a//2,a/2.,b+127):print(t,t.dtype)
    print('Деление создаёт новый массив. В int8 после 127 значения переходят в отрицательную часть по модулю 256 без исключения.')
def task3():
    e=[]
    for typ in (np.float32,np.float64):
        v=float(typ(.1))
        print(repr(v-.1),f'{v-.1:.20e}')
        e.append(abs(D.from_float(v)-D('0.1')))
    print('Относительно float64 вторая ошибка нулевая, отношение не определено. Для точной десятичной 0,1 отношение',e[0]/e[1])
    print('float32 подходит для шумных измерений, float64 предпочтительнее при вычитании близких чисел.')
def task4():
    s=(2,3)
    for a in [np.zeros(s,np.float64),np.zeros(s,np.float32),np.ones(s,np.int16),np.full(s,7,np.uint8)]:print(a.dtype,a.nbytes)
    print('Миллион элементов экономит 4 000 000 байт. Точность уменьшается примерно с 16 до 7 цифр.')
def task5():
    a=b=np.arange(24)
    for s in [(4,6),(2,3,4),(2,2,6),(24,)]:
        b=b.reshape(s)
        print(b.shape,np.array_equal(a,b.ravel()))
    print('Непрерывный буфер допускает смену шагов. Для несовместимых шагов после перестановки осей может потребоваться копия.')
def task6():
    M=np.arange(12).reshape(3,4)
    f,r=M.flatten(),M.ravel()
    print(f.base is None,r.base is not None)
    f[0]=999
    print(M)
    r[1]=888
    print(M,'flatten изолирует изменения. ravel экономит память, когда доступно представление.')
def task7():
    v=np.arange(5)
    for a,name in zip([v[:,None],v[None,:],np.squeeze(v[:,None]),np.arange(6).reshape(2,3).T,v[:,None]+v[None,:]],['Столбец','Строка','Убрана ось длины 1','Обмен осей','Таблица сумм i+j']):
        print(name,a.shape,a)
def task8():
    A=np.arange(6).reshape(2,3)
    B=A.T
    B[0,1]=999
    print(B.base is not None,A,A.strides,B.strides,'Шаги обменялись местами. B[0,1] и A[1,0] используют одну память.')
def task9():
    A=np.arange(6).reshape(2,3)
    B=np.arange(6).reshape(3,2)
    for m in (A@B,A.T@B.T,A*A):print(m.shape,m)
    print('Для A*B последние размерности 3 и 2 несовместимы. @ сворачивает общую ось, * умножает элементы попарно.')
    m=np.diag([2,3])
    print(m*m,m@m)
def task10():
    m=np.arange(12).reshape(3,4)
    for axis in (0,1):
        for f in (np.sum,np.mean,np.argmax):print(f.__name__,axis,'для каждого столбца' if not axis else 'для каждой строки',f(m,axis=axis))
    print('Первый столбец',0+4+8)
def task11():
    X=np.random.default_rng(42).normal(size=(5,3))
    for k in (True,False):
        m=X.mean(0,keepdims=k)
        print(m,m.shape,(X-m).shape,X.std(1,keepdims=k))
    Z=(X-X.mean(1,keepdims=True))/X.std(1,keepdims=True)
    print(Z.mean(1),Z.std(1),'Форма (5,1) растягивается на три столбца. Форма (5,) не совместима с последней осью.')
def task12():
    a=np.arange(10)
    b=a[2:5]
    b[0]=999
    print(a)
    c=a[2:5].copy()
    c[0]=-1
    print(a,'Срез экономит память при чтении. Перед фильтрацией нужна копия для сохранения исходного опыта.')
def task13():
    a=np.random.default_rng(0).normal(size=20)
    for v in (a[a>0],a[(a>-1)&(a<1)],a[[0,5,10,15]],a[abs(a)>2]):print(v.size,v)
    a[a<0]=0
    print(a,'Индексы выбирают каждый пятый элемент с нулевого. Оператор & нужен между двумя булевыми масками одинаковой формы, а выборка уже короче и содержит float.')
def task14():
    X=np.random.default_rng(1).normal(size=(100,3))
    z=(X-X.mean(0))/X.std(0)
    d=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2)
    print(z.mean(0),z.std(0),d.shape,np.allclose(d.diagonal(),0),np.allclose(d,d.T))
def task15():
    raw=np.random.default_rng(42).normal(20,2,(30,4))
    raw[7,2]=100
    print(raw.shape,raw.dtype,raw.size)
    mask=abs(raw-raw.mean(0))>3*raw.std(0)
    print(mask.sum(),np.argwhere(mask))
    a=raw.copy()
    a[mask]=np.nan
    b=np.where(mask,np.nanmean(a,axis=0),a)
    print(a[mask],b[mask],b.T.shape,np.array_equal(b.T.T,b))
    c=b.ravel()
    print(c.shape,np.array_equal(c.reshape(30,4),b))
    print(b.mean(0),b.std(0))
    z=(b-b.mean(0))/b.std(0)
    print(z.mean(0),z.std(0))
    print('Копия сохранила исходный выброс. При заполнении и нормировке вектор из четырёх чисел применился ко всем строкам. На транспонированном массиве потребовалась бы форма (4,1).')
for i in range(1,16):
    print('\nЗадача',i)
    globals()[f'task{i}']()
