"""Independent Dutta 2017 prototype. See AUDIT.md for explicit assumptions."""
from dataclasses import dataclass, asdict
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import normaltest


@dataclass(frozen=True)
class Config:
    block_xyz: tuple = (4, 4, 4)
    spatial_weight: float = 0.1
    slic_tolerance: float = 1e-4
    slic_max_iterations: int = 100
    normality_p: float = 0.05
    em_tolerance: float = 1e-7
    em_max_iterations: int = 5000
    variance_floor: float = 1e-10
    seed: int = 2017

    def validate(self):
        if len(self.block_xyz) != 3 or any(int(v) != v or v < 1 for v in self.block_xyz):
            raise ValueError('block_xyz must be three positive integers')
        if not 0 <= self.spatial_weight <= 1 or not 0 < self.normality_p < 1:
            raise ValueError('invalid weight or significance')
        for v in (self.slic_tolerance, self.em_tolerance, self.variance_floor):
            if not np.isfinite(v) or v <= 0:
                raise ValueError('invalid tolerance/floor')
        if self.slic_max_iterations < 1 or self.em_max_iterations < 1:
            raise ValueError('iteration limits must be positive')


def coordinates(shape):
    """C-order array indices [Z,Y,X] mapped to geometric columns [X,Y,Z]."""
    return np.indices(shape).reshape(3, -1)[::-1].T.astype(float)


def partition(volume, config):
    config.validate()
    v = np.asarray(volume, dtype=float)
    if v.ndim != 3 or not v.size or not np.isfinite(v).all():
        raise ValueError('expected finite nonempty 3D volume')
    pts = coordinates(v.shape)
    lo, span = float(v.min()), float(np.ptp(v))
    values = ((v - lo) / span if span else np.zeros_like(v)).ravel()
    step = np.array(config.block_xyz, dtype=float)
    centers, scalars = [], []
    for z in range(0, v.shape[0], int(step[2])):
        for y in range(0, v.shape[1], int(step[1])):
            for x in range(0, v.shape[2], int(step[0])):
                start = np.array([x, y, z])
                end = np.minimum(start + step, v.shape[::-1])
                c = (start + end - 1) / 2
                centers.append(c)
                ix, iy, iz = np.floor(c).astype(int)
                scalars.append(values.reshape(v.shape)[iz, iy, ix])
    if len(centers) > 65536:
        raise ValueError('single-node uint16 label capacity exceeded')
    centers, scalars = np.array(centers), np.array(scalars)
    converged = False
    previous = None
    retained = np.zeros(v.size, dtype=bool)
    retained_total = 0
    for iteration in range(config.slic_max_iterations):
        distances = np.full(v.size, np.inf)
        labels = np.full(v.size, -1, dtype=int)
        for k, c in enumerate(centers):
            low = np.maximum(np.ceil(c-step).astype(int), 0)
            high = np.minimum(np.floor(c+step).astype(int)+1, v.shape[::-1])
            zz, yy, xx = np.mgrid[low[2]:high[2], low[1]:high[1], low[0]:high[0]]
            ids = np.ravel_multi_index((zz.ravel(), yy.ravel(), xx.ravel()), v.shape)
            delta = pts[ids] - c
            d = (config.spatial_weight * np.linalg.norm(delta / step, axis=1)
                 + (1 - config.spatial_weight) * np.abs(values[ids] - scalars[k]))
            update = ids[d < distances[ids]]
            distances[update] = d[d < distances[ids]]
            labels[update] = k
        missing = labels < 0
        if missing.any():
            if previous is None:
                raise RuntimeError('initial windows left uncovered voxels')
            labels[missing] = previous[missing]
            retained |= missing
            retained_total += int(missing.sum())
        stable = previous is not None and np.array_equal(previous, labels)
        previous = labels
        new, new_s = centers.copy(), scalars.copy()
        counts = np.bincount(labels, minlength=len(centers))
        active = counts > 0
        for axis in range(3):
            sums = np.bincount(labels, weights=pts[:, axis], minlength=len(centers))
            new[active, axis] = sums[active] / counts[active]
        sums = np.bincount(labels, weights=values, minlength=len(centers))
        new_s[active] = sums[active] / counts[active]
        movement = float(np.linalg.norm((new - centers) / step))
        scalar_movement = float(np.linalg.norm(new_s - scalars))
        centers, scalars = new, new_s
        if stable and max(movement, scalar_movement) <= config.slic_tolerance:
            converged = True
            break
    if not converged:
        raise RuntimeError('SLIC did not converge')
    _, labels = np.unique(labels, return_inverse=True)
    return labels.reshape(v.shape).astype(np.uint16), {
        'iterations': iteration + 1, 'movement': movement, 'converged': converged,
        'scalar_movement': scalar_movement, 'retained_unique': int(retained.sum()),
        'retained_total': retained_total, 'retained_final': int(missing.sum())}


def fit_region(values, config):
    x = np.asarray(values, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError('empty/nonfinite region')
    if np.ptp(x) == 0:
        return {'weights': [1.0], 'means': [float(x[0])], 'stds': [0.0],
                'route': 'constant', 'converged': True}
    p = 1.0 if x.size < 8 else normaltest(x).pvalue
    if not np.isfinite(p):
        raise RuntimeError('undefined normality test')
    if p >= config.normality_p:
        return {'weights': [1.0], 'means': [float(x.mean())],
                'stds': [float(x.std())], 'route': 'small' if x.size < 8 else 'normal',
                'converged': True}
    means = np.quantile(x, [1/6, 1/2, 5/6])
    if len(np.unique(means)) < 3:
        means = np.linspace(float(x.min()), float(x.max()), 3)
    variances = np.full(3, max(float(x.var()), config.variance_floor))
    weights = np.full(3, 1/3)
    previous = None
    for iteration in range(config.em_max_iterations):
        lp = (np.log(weights) - .5 * np.log(2 * np.pi * variances)
              - .5 * (x[:, None] - means)**2 / variances)
        norm = logsumexp(lp, axis=1)
        objective = float(norm.mean())
        if not np.isfinite(objective):
            raise RuntimeError('nonfinite EM likelihood')
        if previous is not None and objective < previous - 1e-10:
            raise RuntimeError('EM likelihood decreased')
        if previous is not None and abs(objective - previous) <= config.em_tolerance:
            break
        previous = objective
        r = np.exp(lp - norm[:, None])
        counts = r.sum(0)
        if np.any(counts <= np.finfo(float).tiny):
            raise RuntimeError('collapsed EM component')
        weights = counts / len(x)
        means = (r * x[:, None]).sum(0) / counts
        variances = np.maximum((r * (x[:, None] - means)**2).sum(0) / counts,
                               config.variance_floor)
    else:
        raise RuntimeError('EM did not converge')
    return {'weights': weights.tolist(), 'means': means.tolist(),
            'stds': np.sqrt(variances).tolist(), 'route': 'gmm', 'converged': True,
            'iterations': iteration+1, 'likelihood_change': abs(objective-previous)}


def _groups(labels):
    """Group once, preserving the original C-order RNG assignment within regions."""
    ids = labels.ravel()
    return np.split(np.argsort(ids, kind='stable'), np.cumsum(np.bincount(ids))[:-1])


def build(volume, config=Config()):
    labels, diagnostics = partition(volume, config)
    v = np.asarray(volume, dtype=float)
    lo, span = float(v.min()), float(np.ptp(v))
    normalized = (v - lo) / span if span else np.zeros_like(v)
    models = [fit_region(normalized.ravel()[idx], config) for idx in _groups(labels)]
    return {'labels': labels, 'models': models, 'metadata': {
        'format': 'dutta-independent-v1', 'shape_zyx': list(v.shape),
        'coordinates': 'arrays ZYX; geometry XYZ', 'offset': lo, 'scale': span,
        'config': asdict(config), 'slic': diagnostics}}


def reconstruct(summary, runs=1, seed=2017):
    """Average actual independent realizations; never substitute region means."""
    if not isinstance(runs, int) or runs < 1:
        raise ValueError('runs must be positive integer')
    rng = np.random.Generator(np.random.PCG64(seed))
    labels = summary['labels']
    result = np.zeros(labels.shape, dtype=float)
    groups = _groups(labels)
    for _ in range(runs):
        for k, model in enumerate(summary['models']):
            idx = groups[k]
            components = rng.choice(len(model['weights']), size=idx.size, p=model['weights'])
            draws = rng.normal(np.array(model['means'])[components], np.array(model['stds'])[components])
            result.ravel()[idx] += draws
    m = summary['metadata']
    return result / runs * m['scale'] + m['offset']


def save(summary, path):
    """Exclusive creation; full self-contained file size is the representation size."""
    metadata = dict(summary['metadata'], models=summary['models'])
    header = json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    labels = zlib.compress(summary['labels'].astype('<u2').tobytes(order='C'), level=6)
    payload = b'DUTTA17\x00' + struct.pack('<Q', len(header)) + header + labels
    with Path(path).open('xb') as f:
        f.write(payload)
    return {'total_bytes': len(payload), 'framing_bytes': 16,
            'metadata_and_parameters_bytes': len(header), 'compressed_labels_bytes': len(labels),
            'uncompressed_labels_bytes': summary['labels'].size * 2,
            'distribution_parameter_count': sum(2 if len(m['weights']) == 1 else 9
                                                 for m in summary['models'])}


_HEADER = struct.Struct('<8s4I2d')


def save_packed(summary, path):
    """Lossless parameter storage. Only decode inputs go into the binary."""
    m, models = summary['metadata'], summary['models']
    header = _HEADER.pack(b'DUTTA17B', *summary['labels'].shape, len(models),
                          m['offset'], m['scale'])
    flags = bytes(len(model['weights']) == 3 for model in models)
    params = []
    for flag, model in zip(flags, models):
        params.extend(model['means'])
        params.extend(model['stds'])
        if flag:
            params.extend(model['weights'])
    numbers = np.asarray(params, dtype='<f8').tobytes()
    labels = zlib.compress(summary['labels'].astype('<u2').tobytes(), 6)
    with Path(path).open('xb') as f:
        f.write(header + flags + numbers + labels)
    return dict(total_bytes=Path(path).stat().st_size, framing_bytes=len(header),
                flag_bytes=len(flags), parameter_bytes=len(numbers),
                distribution_parameter_count=len(params), compressed_labels_bytes=len(labels),
                uncompressed_labels_bytes=summary['labels'].size * 2)


def _unpack(data):
    _, z, y, x, n, offset, scale = _HEADER.unpack_from(data)
    flags = data[_HEADER.size:_HEADER.size+n]
    if not 1 <= n <= 65536 or len(flags) != n or max(flags) > 1:
        raise ValueError('invalid region table')
    pos = _HEADER.size+n
    models = []
    for flag in flags:
        k = 3 if flag else 1
        count = 9 if flag else 2
        vals = np.frombuffer(data, '<f8', count, pos)
        pos += count*8
        if not np.isfinite(vals).all() or np.any(vals[k:2*k] < 0):
            raise ValueError('invalid distribution')
        models.append(dict(means=vals[:k].tolist(), stds=vals[k:2*k].tolist(),
                           weights=vals[2*k:].tolist() if flag else [1.0]))
    labels = np.frombuffer(zlib.decompress(data[pos:]), '<u2').reshape(z, y, x).copy()
    if not np.array_equal(np.unique(labels), np.arange(n)):
        raise ValueError('label and model mismatch')
    return dict(labels=labels, models=models, metadata=dict(
        shape_zyx=[z, y, x], offset=offset, scale=scale, format='DUTTA17B'))


def load(path):
    data = Path(path).read_bytes()
    if data[:8] == b'DUTTA17B':
        return _unpack(data)
    if data[:8] != b'DUTTA17\x00':
        raise ValueError('invalid format')
    n = struct.unpack('<Q', data[8:16])[0]
    m = json.loads(data[16:16+n])
    models = m.pop('models')
    raw = zlib.decompress(data[16+n:])
    labels = np.frombuffer(raw, dtype='<u2').reshape(m['shape_zyx']).copy()
    if labels.max() >= len(models):
        raise ValueError('invalid labels')
    return {'metadata': m, 'models': models, 'labels': labels}
