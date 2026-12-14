import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from codec import Config, build, coordinates, fit_region, load, reconstruct, save


class CodecTests(unittest.TestCase):
    def test_coordinate_taylor(self):
        shape = (3, 5, 7)
        xyz = coordinates(shape)
        x, y, z = xyz.T
        field = (x*x + 2*y + 3*z).reshape(shape)
        self.assertEqual(field[2, 4, 6], 50)
        a, p = np.array([2., 1., 1.]), np.array([5., 3., 2.])
        delta = p-a
        taylor = a[0]**2 + 2*a[1] + 3*a[2] + np.dot([2*a[0], 2, 3], delta) + delta[0]**2
        self.assertEqual(taylor, field[2, 3, 5])

    def test_boundaries_determinism_and_serialization(self):
        z, y, x = np.indices((7, 9, 11))
        v = x + .2*y + .03*z
        c = Config(block_xyz=(4, 3, 3))
        a, b = build(v, c), build(v, c)
        np.testing.assert_array_equal(a['labels'], b['labels'])
        self.assertEqual(a['models'], b['models'])
        self.assertEqual(a['labels'].shape, v.shape)
        self.assertEqual(len(np.unique(a['labels'])), len(a['models']))
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d)/'a.bin', Path(d)/'b.bin'
            sizes = save(a, p)
            save(b, q)
            self.assertEqual(p.read_bytes(), q.read_bytes())
            self.assertEqual(sizes['total_bytes'], p.stat().st_size)
            self.assertEqual(sizes['total_bytes'], sum(sizes[k] for k in
                ['framing_bytes', 'metadata_and_parameters_bytes', 'compressed_labels_bytes']))
            restored = load(p)
            np.testing.assert_array_equal(reconstruct(a, 4, 3), reconstruct(restored, 4, 3))
            with self.assertRaises(FileExistsError):
                save(a, p)

    def test_routes_and_normalization(self):
        rng = np.random.default_rng(54)
        normal = fit_region(rng.normal(size=10000), Config())
        self.assertEqual(normal['route'], 'normal')
        mixture = fit_region(np.r_[rng.normal(-2, .2, 4000), rng.normal(2, .2, 4000)], Config())
        self.assertEqual(mixture['route'], 'gmm')
        self.assertEqual(len(mixture['weights']), 3)
        pdf = lambda t: sum(w * norm.pdf(t, m, s) for w, m, s in
                               zip(mixture['weights'], mixture['means'], mixture['stds']))
        self.assertAlmostEqual(quad(pdf, -np.inf, np.inf)[0], 1, places=6)
        self.assertEqual(fit_region(np.arange(5.), Config())['route'], 'small')

    def test_sampling_distribution_and_averaging(self):
        model = {'weights': [.3, .7], 'means': [-2., 1.], 'stds': [.2, .4]}
        summary = {'labels': np.zeros((30, 40, 50), dtype=np.uint16), 'models': [model],
                   'metadata': {'offset': 0., 'scale': 1.}}
        a = reconstruct(summary, 1, 42)
        np.testing.assert_array_equal(a, reconstruct(summary, 1, 42))
        self.assertFalse(np.array_equal(a, reconstruct(summary, 1, 43)))
        mu = .3*(-2) + .7
        variance = .3*(.2**2 + (-2-mu)**2) + .7*(.4**2 + (1-mu)**2)
        self.assertLess(abs(a.mean()-mu), .025)
        self.assertLess(abs(a.var()-variance), .04)
        self.assertLess(abs((a < -1).mean()-.3), .01)
        averaged = reconstruct(summary, 20, 42)
        self.assertLess(abs(averaged.var()-variance/20), .005)
        self.assertGreater(averaged.var(), 0)

    def test_constant_and_invalid(self):
        a = build(np.full((3, 4, 5), 7.))
        np.testing.assert_array_equal(reconstruct(a, 20), np.full((3, 4, 5), 7.))
        with self.assertRaises(ValueError):
            build(np.full((3, 4, 5), np.nan))
        with self.assertRaises(ValueError):
            reconstruct(a, 0)

    def test_actual_realization_average(self):
        # Independent reference that consumes the documented RNG stream, not means.
        model = {'weights': [.25, .75], 'means': [-1., 2.], 'stds': [.3, .6]}
        summary = {'labels': np.zeros((2, 3, 4), dtype=np.uint16), 'models': [model],
                   'metadata': {'offset': 5., 'scale': 2.}}
        rng = np.random.Generator(np.random.PCG64(91))
        draws = []
        for _ in range(3):
            components = rng.choice(2, size=24, p=model['weights'])
            draws.append(rng.normal(np.array(model['means'])[components],
                                    np.array(model['stds'])[components]).reshape(2, 3, 4))
        expected = sum(draws)/3*2+5
        np.testing.assert_array_equal(reconstruct(summary, 3, 91), expected)


if __name__ == '__main__':
    unittest.main()
