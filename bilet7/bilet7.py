import numpy as np

A = np.array([[ 4., -1., 1.],
             [-1., 4., -1.],
             [ 1., -1., 4.]])
b = np.array([7., 1., 3.])
x0 = np.zeros(3)

print("1.  Замеры и типы массивов")
for name, arr in [("A", A), ("b",b), ("x0",x0)]:
    print(f"{name} shape = {arr.shape} dtype = {arr.dtype}" )

d = np.diag(A)
R = A - np.diag(d)

B = -R / d[:, None]
c = b /d
q = np.max(np.abs(B).sum(axis=1))

print("\n2 и 3. Метод Якоби, суммы и невязка")
print(" суммы по столбцам  A.sum(axis=0) = ",A.sum(axis=0))
print(" суммы по столбцам  A.sum(axis=1) = ",A.sum(axis=1))


print("\n Три итерации метода Якоби")
x = x0.copy()
for k in range(1, 4):
    x_new = B @ x + c
    r = b - A @ x_new
    print(f"\nШаг {k} x = {x_new}")
    print(f"Евклидова норма невязки = {np.linalg.norm(r):.6f}")

    if q < 1:
        step = np.max(np.abs(x_new - x))
        error_bound = q / (1 - q) * step
        print(f" Погрешность по каждой координате не больше {error_bound:.6f}")
        x = x_new


print("\n4.Устойчивость и сходимость")
off_diag = np.abs(R).sum(axis=1)
dominant = np.all(np.abs(d) > off_diag)
print("Модули элементов диагонали = ", np.abs(d))
print("Суммы модулей вне диагонали преобладание есть?", "Да" if dominant else "нет")
print("Норма матрицы итерация q=", q)

if q < 1:
    print("Метод Якоби сходится при любом начальном приближении.")
    print(f"После каждого шага остается не более {q:.0%} предыдущей максимальной ошибки")
else:
    print("Эта проверка не гарантирует сходимость метода Якоби")