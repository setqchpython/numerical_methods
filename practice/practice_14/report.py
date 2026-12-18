# Селезнев Александр | РПО 25/2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
rng = np.random.default_rng(17)
truth = np.e-1
sizes = [4,8,16,32,64,128,256]
def integrate(y):
    left = y[:-1:2].mean()
    right = y[2::2].mean()
    return np.array([left,right,y[1::2].mean(),(left+right)/2])
errors = []
for n in sizes:
    y = np.exp(np.linspace(0,1,2*n+1))
    clean = integrate(y)
    assert clean[0]<truth<clean[1]
    errors.append(abs(clean-truth))
    noisy = integrate(y+rng.normal(0,.001,len(y)))
    print(n, 'ошибки',errors[-1], 'с шумом',abs(noisy-truth))
print('Порядки', np.log2(errors[-2]/errors[-1]))
for label,col in zip(['Левые','Правые','Средние','Трапеции'],np.array(errors).T):
    plt.loglog(sizes,col,'o-',label=label)
plt.legend()
plt.xlabel('Число интервалов')
plt.ylabel('Абсолютная ошибка')
plt.grid()
plt.tight_layout()
folder = Path(__file__).parent/'screens'
folder.mkdir(exist_ok=True)
plt.savefig(folder/'convergence.png',dpi=150)
