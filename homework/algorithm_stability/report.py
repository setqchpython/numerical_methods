# Селезнев Александр | РПО 25/2
import math as m,random,sys
import numpy as np
from mpmath import mp
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent/'screens').mkdir(exist_ok=True)
mp.dps=60
def err(v,t):return float(abs(mp.mpf(float(v))-t)/abs(t))
def naive(a):
    s=0.
    for x in a:s+=x
    return s
def plot(x,groups,name):
    plt.figure()
    for label,y in groups.items():plt.loglog(x,y,'o-',label=label)
    plt.legend()
    plt.grid()
    plt.xlabel('Аргумент или размер')
    plt.ylabel('Относительная ошибка')
    plt.tight_layout()
    plt.savefig((Path(__file__).parent/'screens').joinpath(name+'.png'))
    plt.close()
print('1. κ=|xf′/f|. По возрастанию: синус в π/2 даёт 0, корень даёт 1/2, логарифм',1/m.log(1.001),'разность',1.000001/.000001)
print('Сильнее всего относительное возмущение усиливает вычитание единицы из почти равного числа.')
a=1+1e-8
b=1
print('2. κa=|a/(a−b)|, κb=|b/(a−b)|',a/(a-b),b/(a-b))
print('Измеренное усиление',abs(a*(1+1e-9)-a)/abs(a-b)/1e-9)
print('Обе чувствительности велики из-за малого знаменателя. Последние цифры отличаются из-за округления.')
print('3. ε, корни, сдвиг, сдвиг/ε')
for e in [1e-2,1e-4,1e-6]:
    d=m.sqrt(e)
    print(e,1-d,1+d,d,d/e)
print('При уменьшении ε в 100 раз сдвиг падает в 10 раз. Отношение сдвига к возмущению не ограничено.')
def experiment(xs,bad,good,ref):
    errors=[]
    print('x | прямой | устойчивый | эталон | δ1 | δ2')
    for x in xs:
        t=ref(mp.mpf(float(x)))
        u,v=bad(x),good(x)
        row=err(u,t),err(v,t)
        errors.append(row)
        print(x,u,v,mp.nstr(t,19),*row)
    return np.array(errors).T
print('4. f(x)=x хорошо обусловлена, κ=1. Добавление и вычитание большого числа теряет разряды в самом алгоритме.')
experiment([1.,10.,100.,1e4],lambda x:(x+1e17)-1e17,lambda x:x,lambda x:x)
print('5. Малый по модулю корень')
experiment([1e4,1e8,1e12],lambda b:(-b+m.sqrt(b*b-4))/2,lambda b:-2/(b+m.sqrt(b*b-4)),lambda b:(-b+mp.sqrt(b*b-4))/2)
print('При 10⁸ уже заметна потеря точности. При 10¹² прямой способ возвращает нуль.')
cosbad=lambda x:(1-m.cos(x))/x**2
cosgood=lambda x:2*m.sin(x/2)**2/x**2
cosref=lambda x:(1-mp.cos(x))/x**2
X=[1e-2,1e-4,1e-6,1e-8,1e-10]
print('6. Косинус')
e,g=experiment(X,cosbad,cosgood,cosref)
plot(X,{'Разность':e,'Синус':g},'cos')
print('Первое превышение 1%',next(x for x,v in zip(X,e) if v>.01))
print('Вблизи 1 вычитание уничтожает точность. Тождество с синусом устраняет вычитание.')
sqrtbad=lambda x:m.sqrt(x+1)-m.sqrt(x)
sqrtgood=lambda x:1/(m.sqrt(x+1)+m.sqrt(x))
sqrtref=lambda x:mp.sqrt(x+1)-mp.sqrt(x)
print('7. Разность корней')
experiment([1e4,1e8,1e12,1e14,1e16],sqrtbad,sqrtgood,sqrtref)
print('Ошибка растёт примерно как εx. Оценка наклона ниже в п. 12.')
print('8. Логарифм')
experiment([1e-2,1e-8,1e-12,1e-16],lambda x:m.log(1+x),m.log1p,lambda x:mp.log(1+x))
print('log1p принимает малую добавку отдельно, сохраняя информацию, которую теряет округлённая сумма 1+x. Аналогично expm1 избегает потери при вычитании 1, hypot защищает от проблем масштаба.')
print('9. Гармоническая сумма')
N=[10**5,10**6,10**7]
errors={f.__name__:[] for f in (naive,sum,m.fsum)}
for n in N:
    t=mp.harmonic(n)
    for f in [naive,sum,m.fsum]:
        errors[f.__name__].append(err(f(1/k for k in range(1,n+1)),t))
    print(n,*[v[-1] for v in errors.values()])
plot(N,errors,'sum')
print('Эмпирический наклон',np.polyfit(np.log(N),np.log(errors['naive']),1)[0])
print('Первый выход за 10⁻¹⁰',next((n for n,v in zip(N,errors['naive']) if v>1e-10),'отсутствует'))
print('10. Фактор, две ошибки, изменение в десятичных порядках')
x=1e-4
low=err((np.float32(1)-np.cos(np.float32(x)))/np.float32(x*x),cosref(mp.mpf(x)))
for label,u,v in [('Аргумент 0.01 → 0.0001',e[0],e[1]),('float64 → float32',e[1],low),('Прямой → устойчивый',e[1],g[1])]:
    print(label,u,v,m.log10(v/u))
print('Сокращение усиливает ошибку округления. При меньшей разрядности эффект наступает раньше. Замена алгоритма помогает без изменения задачи.')
u=(1.+1e-18)-1
v=m.exp(1e-18)-1
print('11. Оба округлились до нуля',u,v,u==v,err(u,mp.mpf('1e-18')),err(v,mp.expm1(mp.mpf('1e-18'))))
print('Для проверки одной функции exp(x)−1 сравню ещё две реализации.')
w=m.pow(m.e,1e-18)-1
print(w==v,err(w,mp.expm1(mp.mpf('1e-18'))),'Совпадение float не подтверждает точность.')
print('12. Масштабная зависимость')
X=np.logspace(2,16,29)
e,g=experiment(X,sqrtbad,sqrtgood,sqrtref)
plot(X,{'Вычитание':e,'Рационализация':g,'εx':np.finfo(float).eps*X},'sqrt')
print('Наклон',np.polyfit(np.log(X),np.log(e),1)[0],'Теория даёт порядок 1. В одной точке случайное округление могло бы скрыть тенденцию.')
print('13.',sys.version,np.__version__)
def trial(seed):
    random.seed(seed)
    res=[]
    for a in [[random.random() for _ in range(10**5)],np.random.default_rng(seed).random(10**5).tolist()]:
        res.append((sum(a),m.fsum(a),float(np.sum(a))))
    print(seed,res)
    return res
assert trial(42)==trial(42)
trial(43)
print('Одинаковые генераторы с одним seed дают повторяемый порядок вычислений. Смена данных меняет и округления. Два запуска не доказывают систематического смещения.')
print('14. Аргументы, цикл, fsum')
for arr in [[1e300,1e-300,-1e300],[0.,1e-320],[1.,m.inf],[1.,m.nan],[m.inf,-m.inf],[1e300,1e-300,0.,1e-320,m.inf,m.nan]]:
    try: result=m.fsum(arr)
    except ValueError: result='Неопределённая сумма бесконечностей'
    print(arr,naive(arr),result)
print('NaN распространяется в обоих случаях. Бесконечность одного знака сохраняется. До суммирования следует проверять isfinite и явно решать, что делать с пропусками.')
print('15. Цель: оценить точность ln(1+x). Сравнение math.log и log1p с независимым эталоном mpmath, 60 знаков.')
experiment(np.logspace(-18,-1,18),lambda x:m.log(1+x),m.log1p,lambda x:mp.log(1+x))
print('При x порядка 0,1 оба способа пригодны. Около 10⁻¹⁶ прямая сумма округляется до 1 и ошибка доходит до 100%. log1p удерживает относительную ошибку порядка машинной точности или меньше.')
