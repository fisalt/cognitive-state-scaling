import unittest
from collections import Counter
from unittest.mock import patch
import numpy as np

from position_kv import (
    PositionBank,
    CapacityError,
    dense_dictionary,
    position_digits,
    make_paths,
    fp8_values,
)


def finite(rng, n):
    x = rng.integers(0, 256, size=(n, 128), dtype=np.uint8)
    x[(x & 127) == 127] = 1
    return x


def bank(w=32, layout="byte", base=0, page=13):
    return PositionBank(
        max_rows=1000,
        budget_bytes=1 << 20,
        index_bytes=w,
        page_rows=page,
        layout=layout,
        base=base,
    )


class PositionTests(unittest.TestCase):
    def test_position_digits(self):
        for w in (16, 32):
            for base in (253, 65533, 2**64 - 3, 2 ** (8 * w) - 8):
                digits = position_digits(base, 8, w)
                self.assertEqual(
                    [int.from_bytes(r.tobytes(), "little") for r in digits],
                    list(range(base, base + 8)),
                )
            with self.assertRaises(OverflowError):
                position_digits(2 ** (8 * w) - 2, 3, w)
        with self.assertRaises(ValueError):
            bank(28)

    def test_dense_decomposition_and_byte_identity(self):
        for w in (16, 32):
            C = dense_dictionary(w)
            L = 256 + w
            self.assertEqual(C.shape, (L, 256, L))
            kv = np.arange(256, dtype=np.uint8).reshape(1, 256)
            word = make_paths(
                kv[:, :128], kv[:, 128:], start=2**90 + 256, index_bytes=w
            )[0]
            np.testing.assert_array_equal(C[np.arange(L), word].sum(axis=0), word)
            for layout in ("byte", "bits"):
                m = bank(w, layout, base=2**90 + 256, page=1)
                m.append_paths(word[None])
                np.testing.assert_array_equal(m.restore()[0], word)
                # NaN codes survive storage, but cannot define finite attention.
                with self.assertRaises(ValueError):
                    m.attention(np.ones(128))

    def test_paged_restore_duplicate_rows_and_mask(self):
        rng = np.random.default_rng(1)
        for w in (16, 32):
            for layout in ("bits", "byte"):
                base = 2**96 - 4
                m = bank(w, layout, base)
                k, v = finite(rng, 129), finite(rng, 129)
                k[26] = k[0]
                v[26] = v[0]
                words = make_paths(k, v, start=base, index_bytes=w)
                m.append_paths(words[:3])
                m.append(k[3:65], v[3:65])
                m.append_paths(words[65:])
                self.assertEqual(len(m), 129)
                np.testing.assert_array_equal(m.restore(), words)
                self.assertEqual(
                    Counter(map(bytes, m.restore()[:, :256])),
                    Counter(map(bytes, words[:, :256])),
                )
                for p in words:
                    self.assertEqual(m.log_mass(p), 0.0)
                for j in [0, 128, 256, w + 255]:
                    p = words[60].copy()
                    p[j] ^= 1
                    self.assertTrue(np.isneginf(m.log_mass(p)))
                self.assertLessEqual(m.used_bytes, m.budget_bytes)
                self.assertEqual(len(m._arena), m.budget_bytes)

    def test_adjacent_relation_is_ambiguous(self):
        k = np.zeros((2, 128), np.uint8)
        v = k.copy()
        k[1, 0] = 42
        v[1, 12] = 51
        p = make_paths(k, v)
        swapped = p.copy()
        swapped[:, 256:] = swapped[::-1, 256:]

        def adjacency(a):
            return [Counter(map(tuple, a[:, i : i + 2])) for i in range(287)]

        self.assertEqual(adjacency(p), adjacency(swapped))
        m = bank()
        m.append_paths(p)
        self.assertEqual([m.path_mass(x) for x in swapped], [0, 0])

    def test_all_causal_outputs_against_dense(self):
        rng = np.random.default_rng(19)
        k, v = finite(rng, 29), finite(rng, 29)
        k[17] = k[3]
        v[17] = v[3]
        vals = fp8_values()
        queries = rng.normal(size=(29, 4, 128)) * 0.003
        for w in (16, 32):
            m = bank(w, layout="bits", page=9)
            m.append(k, v)
            for t, q in enumerate(queries, 1):
                scores = q @ vals[k[:t]].T / np.sqrt(128.0)
                a = np.exp(scores - scores.max(axis=1, keepdims=True))
                expected = (a / a.sum(axis=1, keepdims=True)) @ vals[v[:t]]
                with patch.object(
                    m, "restore", side_effect=AssertionError("offline path used")
                ):
                    for mode in ("concat", "direct", "slots"):
                        np.testing.assert_allclose(
                            m.attention(q, stop=t, mode=mode),
                            expected,
                            rtol=1.0e-11,
                            atol=1.0e-11,
                        )

    def test_online_duplicates_and_scaling(self):
        k = np.zeros((3, 128), np.uint8)
        v = k.copy()
        k[2, 0] = 56
        v[2, 0] = 56
        q = np.zeros(128)
        q[0] = np.sqrt(128.0)
        for layout in ("byte", "bits"):
            m = bank(16, layout=layout, page=2)
            with self.assertRaises(ValueError):
                m.attention(q)
            m.append(k[:2], v[:2])
            self.assertEqual(m.attention(q)[0], 0)
            m.append(k[2:], v[2:])
            self.assertAlmostEqual(m.attention(q)[0], np.e / (2 + np.e))

    def test_transactional_failure(self):
        rng = np.random.default_rng(4)
        k, v = finite(rng, 41), finite(rng, 41)
        m = PositionBank(max_rows=50, budget_bytes=6000, page_rows=10)
        m.append(k[:5], v[:5])
        before = m.restore()
        with self.assertRaises(CapacityError):
            m.append(k[5:], v[5:])
        np.testing.assert_array_equal(m.restore(), before)
        m.append(k[5:10], v[5:10])
        np.testing.assert_array_equal(m.restore()[:, :128], k[:10])
        with self.assertRaises(CapacityError):
            m.append(k, v)
        with self.assertRaises(ValueError):
            m.append_paths(m.restore())
        with self.assertRaises(ValueError):
            m.attention(np.zeros(128), stop=11)
        before = m.restore()
        with self.assertRaises(ValueError):
            m.append_paths(make_paths(k[:10], v[:10], start=11))
        np.testing.assert_array_equal(m.restore(), before)


if __name__ == "__main__":
    unittest.main()
