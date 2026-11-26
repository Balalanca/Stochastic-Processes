import numpy as np

def walk(n, d, rng):
    if n < 0 or d < 1: raise ValueError('invalid size')
    steps = np.zeros((n,d), dtype=int)
    steps[np.arange(n), rng.integers(d,size=n)] = rng.choice([-1,1],size=n)
    return np.vstack((np.zeros((1,d),dtype=int), np.cumsum(steps,axis=0)))

def returns(path):
    return int(np.all(path[1:] == path[0], axis=1).sum())

def squared_displacement(path):
    delta = path[-1]-path[0]
    return float(delta @ delta)

def pivot(path,rng):
    i = rng.integers(len(path))
    rotations = np.array([[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]])
    candidate = path.copy()
    candidate[i+1:] = (path[i+1:]-path[i]) @ rotations[rng.integers(3)].T + path[i]
    return candidate if len(set(map(tuple,candidate))) == len(candidate) else path

def saw_samples(n,rng,burn=1000,thin=10,samples=200):
    path = np.column_stack((np.arange(n+1),np.zeros(n+1,dtype=int)))
    for _ in range(burn): path=pivot(path,rng)
    out=[]
    for _ in range(samples):
        for _ in range(thin): path=pivot(path,rng)
        out.append(squared_displacement(path))
    return np.array(out)
