"""Small synthetic validation only. Refuses to reuse output directories."""
import argparse
import json
import platform
import sys
from pathlib import Path
import time

import numpy as np
import scipy
from codec import Config, build, load, reconstruct, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    z, y, x = np.indices((12, 14, 16))
    v = (.2*x/15 + .15*y/13 + .1*z/11 + .5*((x-8)**2+(y-7)**2+(z-6)**2 < 16)).astype('float64')
    config = Config()
    start = time.perf_counter()
    summary = build(v, config)
    construction_seconds = time.perf_counter() - start
    sizes = save(summary, out/'summary.bin')
    restored = load(out/'summary.bin')
    rows = []
    for runs in (1, 20):
        for seed in (10, 11, 12):
            start = time.perf_counter()
            rec = reconstruct(restored, runs, seed)
            seconds = time.perf_counter() - start
            np.testing.assert_array_equal(rec, reconstruct(summary, runs, seed))
            error = rec-v
            mse = float(np.mean(error**2))
            rows.append({'runs': runs, 'seed': seed, 'mae': float(np.mean(abs(error))),
                         'rmse': float(np.sqrt(mse)), 'psnr': float(10*np.log10(1/mse)),
                         'decode_seconds': seconds, 'throughput_voxels_per_second': v.size/seconds})
            np.save(out/f'reconstruction_R{runs}_seed{seed}.npy', rec)
    np.save(out/'source.npy', v)
    report = {'status': 'synthetic_only_not_formal', 'case': 'synthetic_sphere_plus_ramp_12x14x16',
              'command': sys.argv, 'python': platform.python_version(), 'numpy': np.__version__,
              'scipy': scipy.__version__, 'checkpoint': 'NOT_APPLICABLE', 'primitive_count': 'NOT_APPLICABLE',
              'selection': 'no tuning or checkpoint selection', 'mask': 'all voxels',
              'psnr_data_range': 1.0, 'coordinates': 'array ZYX geometry XYZ',
              'construction_seconds': construction_seconds, 'regions': len(summary['models']),
              'storage': sizes, 'source_float64_bytes': v.nbytes,
              'compression_ratio_float64': v.nbytes/sizes['total_bytes'],
              'peak_memory': 'UNKNOWN', 'evaluations': rows}
    text = json.dumps(report, indent=2, allow_nan=False)
    (out/'report.json').write_text(text, encoding='utf-8')
    json.loads((out/'report.json').read_text(encoding='utf-8'))
    print(text)


if __name__ == '__main__':
    main()
