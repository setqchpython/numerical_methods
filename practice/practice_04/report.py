# Селезнев Александр | РПО 25/2
import numpy as np
x = np.arange(12, dtype=np.int64)
a = x.reshape(4,3)
b, c = a[:,1], a[:,1].copy()
b[0] = 100
assert x[1] == 100 and c[0] == 1
print(a, 'форма', a.shape, 'шаги', a.strides)
print('Срез и копия', b, c)
print('Суммы строк', a.sum(axis=1))
print('Средние столбцов', a.mean(axis=0))
print(a + [2,3,4])
