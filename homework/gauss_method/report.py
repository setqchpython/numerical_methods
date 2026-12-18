# Селезнев Александр | РПО 25/2
import numpy as np
def gauss_solve(A,b,pivot=True):
    M=np.column_stack([A,b]).astype(float)
    print('Начало',M,sep='\n')
    swaps=0
    n=len(A)
    for k in range(n):
        r=k+np.argmax(abs(M[k:,k])) if pivot else k
        if r!=k:
            M[[k,r]]=M[[r,k]]
            swaps+=1
            print('Обмен',k+1,r+1)
        if abs(M[k,k])<1e-14: raise ValueError('Нулевой ведущий элемент')
        for j in range(k+1,n):
            q=M[j,k]/M[k,k]
            M[j]-=q*M[k]
            print(f'R{j+1} -= {q:g} R{k+1}',M,sep='\n')
    x=np.zeros(n)
    for k in reversed(range(n)):
        x[k]=(M[k,-1]-M[k,k+1:n]@x[k+1:])/M[k,k]
    return x,swaps

def compare(name,A,b):
    A,b=np.array(A,float),np.array(b,float)
    diag=abs(A.diagonal())
    rest=abs(A).sum(1)-diag
    print(name,'диагональ, остальные, преобладание',np.c_[diag,rest,diag>rest])
    det,rank,cond=np.linalg.det(A),np.linalg.matrix_rank(A),np.linalg.cond(A)
    print('det, ранг, cond',det,rank,cond)
    if rank<len(A):return
    ref=np.linalg.solve(A,b)
    errors=[]
    for pivot in [False,True]:
        x,m=gauss_solve(A,b,pivot)
        print('pivot | решение | совпадает | обмены | подстановка',pivot,x,np.allclose(x,ref),m,A@x)
        errors.append(np.max(abs(x-ref)))
    print('Система | преобладание | det | cond | ошибки без и с выбором',name,all(diag>rest),det,cond,*errors)
compare('1',[[2,4,-2],[1,3,1],[3,5,-3]],[2,7,1])
print('В первом столбце 3 больше 2 по модулю. Деление на 2 допустимо, но даёт множитель 1,5, а выбор 3 удерживает модули множителей в пределах 1.')
A=np.array([[10,2,1],[1,8,2],[2,1,12]])
for name,C in [('A',A),('B',A[:,::-1])]:compare(name,C,[13,11,15])
print('В заданных числах переставлены столбцы, правые части одинаковы. Строгое преобладание защищает от нулевых ведущих элементов. В B множитель 12 может усиливать округление, но на этих данных ошибки малы. Перестановка строк ограничивает множители и не меняет спектральную обусловленность, которая и так хорошая.')
