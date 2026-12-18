# Селезнев Александр | РПО 25/2
import math as m
from decimal import Decimal as D,getcontext
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)
import numpy as np
import matplotlib.pyplot as plt

def relative_error(approx,exact):
    return abs(approx-exact)/abs(exact) if exact else float('inf')
def compare(v,t):
    print(v,'Δ',abs(v-t),'δ, %',100*relative_error(v,t))
def naive(arr):
    s=0.
    for a in arr:s+=a
    return s
pairs=[(3.14,m.pi),(2.718,m.e),(9.8,9.81),(.333,1/3)]
print('1. Абсолютная и относительная ошибки')
for v,t in pairs:compare(v,t)
print('От лучшего по Δ: e, 1/3, π, g. По δ: e, π, 1/3, g. Деление на эталон меняет масштаб.')
print('2. Мост и болт')
compare(1247,1250)
compare(9.7,10)
print('3 м больше 0,3 мм. В процентах болт хуже, 3% против 0,24%.')
print('3.',[relative_error(*p) for p in pairs],relative_error(1,0))
print('При нулевом эталоне доля не определена. Возвращаю бесконечность как сигнал.')
print('4. Из 0,999t ≤ 47,3 ≤ 1,001t получаем замкнутый интервал',47.3/1.001,47.3/.999)
print('5. Граница 0,3/0,005 = 60. При |T|<60 лучше B, на границе гарантии равны, выше лучше A.')
print('6. 4,520·10⁻³ (4), 1,2·10³ (2), 1,200·10⁰ (4), 1,003·10¹ (4), 3,050·10⁻² (4), 2,5·10⁵ (2). Для целых 1200 и 250000 взят минимум. Конечные нули могут быть значащими, точность надо уточнить.')
print('7. 4,74 ± 0,02. Три цифры, последняя в сотых. Более мелкие разряды создали бы видимость недоступной точности.')
a=np.random.default_rng(42).integers(0,10,10**6)+.5
print('8.',[round(x) for x in [.5,1.5,2.5,3.5,-.5,-1.5,-2.5]])
print('Сдвиг вверх, к чётному и разность',sum(np.ceil(a)-a),sum(np.rint(a)-a),sum(np.ceil(a)-np.rint(a)))
print('При равновероятных половинах чётные и нечётные направления компенсируются в среднем. Постоянное округление вверх добавляет 500000 единиц и искажает итог.')
a=[1/k for k in range(1,101)]
t=m.fsum(a)
s=naive(a)
r=naive(round(x,3) for x in a)
print('9. Эталон',t)
for v in [s,r]:compare(v,t)
print('Отношение ошибок',abs(r-t)/abs(s-t) if s!=t else 'делитель равен нулю')
print('Каждое округление добавляет ошибку. Округлять стоит только итог.')
v=.1+.2
print('10.',v,v==.3,m.isclose(v,.3))
compare(v,.3)
print('В двоичной записи одна десятая бесконечно повторяется. Память хранит только ближайшее доступное число. При сложении остатки округлений становятся заметны.')
print('11. Потеря цифр')
compare((1+1e-15)-1,1e-15)
getcontext().prec=50
b=1e8
t=-D(2)/(D(b)+(D(b)**2-4).sqrt())
for x in [(-b+m.sqrt(b*b-4))/2,-2/(b+m.sqrt(b*b-4))]:compare(D(x),t)
print('Сокращение стирает значащие разряды малого по модулю корня. Рационализация заменяет вычитание сложением.')
a=[.1]*10**6
print('12. Цикл, sum, fsum')
for f in [naive,sum,m.fsum]:compare(f(a),1e5)
print('При нулевой ошибке fsum выигрыш в разах не определён. Наивный цикл теряет младшие разряды при каждом шаге.')
a=[1e-10]*500000+[1e6]*500000
print('13. Сначала малые, затем сначала большие. Эталон',m.fsum(a))
for v in [naive(a),naive(reversed(a))]:compare(v,m.fsum(a))
print('Малые слагаемые лучше объединить заранее. По одному они меньше шага сетки float около большой суммы.')
x=1.
err=[]
for k in range(1,10001):
    x*=1.0001
    err.append(relative_error(x,m.exp(k*m.log(1.0001))))
print('14.',x,m.exp(10000*m.log(1.0001)),max(err))
for eps in [1e-9,1e-6,1e-3]:print(eps,next((i+1 for i,e in enumerate(err) if e>eps),'нет превышения'))
plt.plot(range(1,10001),err)
plt.xlabel('Номер шага')
plt.ylabel('Относительная ошибка')
plt.tight_layout()
plt.savefig((Path(__file__).parent/'screens').joinpath('growth.png'))
print('Ошибка меняется немонотонно. Умножение на общий множитель сохраняет уже накопленную относительную ошибку и добавляет новое округление.')
getcontext().prec=28
x,y,z=0.,D('0'),0
for _ in range(10**6):
    x+=.01
    y+=D('0.01')
    z+=1
print('15. Float, Decimal, копейки',x,y,z)
compare(D(x),y)
print('Для фиксированных копеек подходят целые или Decimal. Двоичное представление одной копейки приближённое.')
a=np.random.default_rng(5).random(100000).tolist()
t=m.fsum(a)/len(a)
print('16. Среднее и отклонение от fsum в ε')
for v in [naive(a)/len(a),sum(a)/len(a),t,np.mean(a)]:print(v,abs(v-t)/m.ulp(1.))
print('fsum сохраняет частичные суммы с разными порядками. Попарное сложение NumPy уменьшает потери, но порядок отличается и совпадение не гарантировано.')
