"""Lattice random walks and self-avoiding walks, with explicit step counts."""
import numpy as np

ROTATIONS = np.array([[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]])


def walk(n, d, rng):
    """Return n+1 positions, including the origin, for n unit steps."""
    if n < 0 or d < 1:
        raise ValueError('invalid size')
    increments = np.zeros((n, d), dtype=np.int32)
    increments[np.arange(n), rng.integers(d, size=n)] = rng.choice([-1,1], size=n)
    return np.vstack((np.zeros((1,d), dtype=np.int32), np.cumsum(increments, axis=0)))


def returns(path):
    return int(np.all(path[1:] == path[0], axis=1).sum())


def recurrence_samples(lengths, d, trials, rng):
    """Use prefixes of independent long paths to estimate the return curves."""
    lengths = np.asarray(lengths, dtype=int)
    if lengths.ndim != 1 or not len(lengths) or np.any(lengths < 1) or trials < 2:
        raise ValueError('positive lengths and at least two trials required')
    out = np.empty((trials, len(lengths)), dtype=int)
    for i in range(trials):
        path = walk(int(lengths.max()), d, rng)
        cumulative = np.cumsum(np.all(path[1:] == 0, axis=1))
        out[i] = cumulative[lengths - 1]
    return out


def recurrence_reference(lengths, d):
    """Asymptotic expected return counts; d>=3 limits are reference constants."""
    n = np.asarray(lengths, dtype=float)
    if d == 1:
        return np.sqrt(2*n/np.pi)
    if d == 2:
        return np.log(n)/np.pi
    if d in (3,4):
        # Green function G(0)-1 of the simple hypercubic walk.
        return np.full(n.shape, {3:0.516386,4:0.239467}[d])
    raise ValueError('reference available for d=1..4')


def count_self_intersections(path):
    """Count repeated vertex visits, including repeats of the origin."""
    points = np.asarray(path, dtype=np.int64)
    if points.ndim == 2 and points.shape[1] == 2 and len(points):
        shifted = points - points.min(axis=0)
        width = int(shifted[:,1].max()) + 1
        if int(shifted[:,0].max()) * width + width - 1 <= np.iinfo(np.int64).max:
            keys = shifted[:,0]*width + shifted[:,1]
            return len(points) - len(np.unique(keys))
    return len(points) - len(set(map(tuple, points)))


def squared_displacement(path):
    delta = path[-1] - path[0]
    return float(delta @ delta)


def propose_pivot(path, rng):
    """Rotate the tail about a uniformly selected nonterminal vertex."""
    if len(path) < 2:
        return path.copy()
    i = rng.integers(len(path)-1)
    candidate = path.copy()
    candidate[i+1:] = (path[i+1:]-path[i]) @ ROTATIONS[rng.integers(3)].T + path[i]
    return candidate


def initial_saw(n, rng, max_tries=100000):
    """Intersection-reduction initialization. Raise instead of returning an invalid walk."""
    path = walk(n, 2, rng)
    intersections = count_self_intersections(path)
    for _ in range(max_tries):
        if intersections == 0:
            return path
        candidate = propose_pivot(path, rng)
        score = count_self_intersections(candidate)
        if score <= intersections:
            path, intersections = candidate, score
    if intersections == 0:
        return path
    raise RuntimeError('SAW initialization did not converge')


def pivot(path, rng):
    candidate = propose_pivot(path, rng)
    return candidate if count_self_intersections(candidate) == 0 else path


def saw_samples(n, rng, burn=1000, thin=10, samples=500, start='straight'):
    """Sample squared end-to-end distances. Retain rejected states in the chain."""
    if n < 1 or burn < 0 or thin < 1 or samples < 1:
        raise ValueError('invalid sampling parameters')
    if start == 'straight':
        path = np.column_stack((np.arange(n+1), np.zeros(n+1,dtype=int)))
    elif start == 'intersection-reduction':
        path = initial_saw(n, rng)
    else:
        raise ValueError('unknown initialization')
    for _ in range(burn):
        path = pivot(path, rng)
    out = np.empty(samples)
    for i in range(samples):
        for _ in range(thin):
            path = pivot(path, rng)
        out[i] = squared_displacement(path)
    return out


def scaling_fit(x,y):
    x,y = np.asarray(x),np.asarray(y)
    good = (x>0)&(y>0)&np.isfinite(x)&np.isfinite(y)
    if np.sum(good)<2 or len(np.unique(x[good]))<2:
        raise ValueError('insufficient positive distinct observations')
    slope, intercept = np.polyfit(np.log(x[good]), np.log(y[good]),1)
    return float(slope),float(intercept)
