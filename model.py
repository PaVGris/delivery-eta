import math
from statistics import median, mean

from common import FEATURES, quantile
from data import snapshot


def vector(values, names=FEATURES):
    return [1.0] + [values[k] for k in names]


def solve(matrix):
    # Gaussian elimination with partial pivoting on a 4 x 5 augmented matrix.
    n = len(matrix)
    for i in range(n):
        pivot = max(range(i,n), key=lambda k:abs(matrix[k][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        divisor = matrix[i][i]
        matrix[i] = [v/divisor for v in matrix[i]]
        for k in range(n):
            if k != i:
                factor = matrix[k][i]
                matrix[k] = [a-factor*b for a,b in zip(matrix[k],matrix[i])]
    return [row[-1] for row in matrix]


def cell(x):
    return f"{min(4,int(x[1]/200))},{min(3,int(x[2]*4))},{x[3]}"


def predict(bundle, values):
    x = vector(values,bundle["features"])
    y = sum(a*b for a,b in zip(bundle["weights"],x))
    return max(1,min(168,y + bundle["offsets"].get(cell(x),0)))


def ladder(rows, version):
    samples = [(vector(snapshot(r["events"],r["decision"])),r["hours"]) for r in rows]
    target = median(y for _,y in samples)
    base = dict(version=version, data_schema="order-v1", transform="named-v1", features=FEATURES,
                fallback=target, radius=0, offsets={}, weights=[target,0,0,0], kind="median")
    matrix = [[sum(x[i]*x[j] for x,_ in samples) for j in range(4)] +
              [sum(x[i]*y for x,y in samples)] for i in range(4)]
    linear = dict(base, weights=solve(matrix),kind="linear")
    bins = {}
    for x,y in samples:
        residual = y-sum(a*b for a,b in zip(linear["weights"],x))
        bins.setdefault(cell(x),[]).append(residual)
    grid = dict(linear,kind="linear_grid",offsets={k:mean(v) for k,v in bins.items()})
    return [base,linear,grid]


def errors(bundle, rows):
    return [r["hours"]-predict(bundle,snapshot(r["events"],r["decision"])) for r in rows]


def calibrate(bundle, rows):
    residuals = sorted(map(abs,errors(bundle,rows)))
    rank = min(len(rows),math.ceil(.9*(len(rows)+1)))
    return dict(bundle,radius=residuals[rank-1])


def metrics(bundle, rows):
    e = errors(bundle,rows)
    return dict(n=len(e),mae=mean(map(abs,e)),under_n=sum(v>0 for v in e),
                under_hours_per_order=mean(max(0,v) for v in e),
                coverage=mean(abs(v)<=bundle["radius"] for v in e),width=2*bundle["radius"])
