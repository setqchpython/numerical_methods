# Селезнев Александр | РПО 25/2
from timeit import repeat
from statistics import median
from sys import getsizeof
n = 20000
a = list(range(n))
s = set(a)
def loop():
    result = []
    for i in range(n):
        result.append(i*i)
    return result
def comprehension():
    return [i*i for i in range(n)]
assert loop() == comprehension()
for name, fn in [('список',lambda:n in a),('множество',lambda:n in s),('append',loop),('генератор списка',comprehension)]:
    print(name, median(repeat(fn, number=50, repeat=5))*1e6/50, 'мкс')
print('Размер контейнеров в байтах',getsizeof(a),getsizeof(s))
