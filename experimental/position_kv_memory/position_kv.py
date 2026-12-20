"""Position-conditioned FP8 path memory. NumPy inference reference, one KV head."""
from __future__ import annotations

import operator
import struct

import numpy as np
import zstandard as zstd


class CapacityError(BufferError):
    """The write does not fit. No rows from this call have been committed."""


def _uint8_rows(x, width):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim != 2 or x.shape[1] != width:
        raise ValueError(f"expected a uint8 array [n,{width}]")
    return x


def fp8_values():
    """All E4M3FN byte codes in order, including signed zero and two NaNs."""
    i = np.arange(256)
    a = i & 127
    y = np.where(a < 8, a / 512.0, (1 + (a & 7) / 8.0) * np.exp2(a // 8 - 7))
    y[a == 127] = np.nan
    return np.where(i < 128, y, -y)


_LOOKUP = fp8_values()
_LOOKUP.flags.writeable = False


def _check_width(width):
    width = operator.index(width)
    if width not in (16, 32):
        raise ValueError("index_bytes must be 16 or 32")
    return width


def position_digits(start, n, width):
    """Little-endian base-256 addresses. Python integers allow carries beyond 64 bits."""
    width = _check_width(width)
    start, n = operator.index(start), operator.index(n)
    if start < 0 or n < 0 or start + n > 1 << (8 * width):
        raise OverflowError("the requested range does not fit the position field")
    out = np.empty((n, width), dtype=np.uint8)
    i = 0
    while i < n:
        high, low = divmod(start + i, 1 << 64)
        take = min(n - i, (1 << 64) - low)
        part = out[i : i + take]
        part[:, :8] = (
            (np.arange(take, dtype="<u8") + np.uint64(low))
            .astype("<u8")
            .view(np.uint8)
            .reshape(-1, 8)
        )
        part[:, 8:] = np.frombuffer(high.to_bytes(width - 8, "little"), np.uint8)
        i += take
    return out


def make_paths(k, v, *, start=0, index_bytes=32):
    """K and V are bytes of post-RoPE FP8 K and unrotated FP8 V."""
    k, v = _uint8_rows(k, 128), _uint8_rows(v, 128)
    return np.concatenate((k, v, position_digits(start, len(k), index_bytes)), axis=1)


def dense_dictionary(index_bytes=32):
    """Optional dense byte form of the static diagonal dictionary C[j,a,:]."""
    levels = 256 + _check_width(index_bytes)
    result = np.zeros((levels, 256, levels), dtype=np.uint8)
    j = np.arange(levels)
    result[j, :, j] = np.arange(256, dtype=np.uint8)
    return result


def decode_scores(q, paths):
    """Literal [q,0] [K,I]^T / sqrt(128), for already validated positive paths."""
    q = np.asarray(q, dtype=np.float64)
    width = _check_width(paths.shape[1] - 256)
    k = _LOOKUP[paths[:, :128]]
    extended_k = np.concatenate((k, paths[:, 256:]), axis=1)
    extended_q = np.pad(q, ((0, 0), (0, width)))
    return (extended_q @ extended_k.T) / np.sqrt(128.0)


class PositionBank:
    """Exact within a byte and row limit. Positions form a contiguous increasing range.

    The logical position/slot relation is one-hot for every (position, level).
    Each page stores the eight binary projections of these conditional counts.
    The directory, tail and compressed pages all live inside one fixed arena.
    This object is single-writer. Do not mutate it while consuming an iterator.
    """

    _HEADER = 128

    def __init__(
        self,
        *,
        budget_bytes,
        max_rows,
        index_bytes=32,
        page_rows=4096,
        base=0,
        layout="byte",
    ):
        self.index_bytes = _check_width(index_bytes)
        self.levels = 256 + self.index_bytes
        self.page_rows = operator.index(page_rows)
        self.base = operator.index(base)
        self.max_rows = operator.index(max_rows)
        self.layout = layout
        if layout not in ("byte", "bits"):
            raise ValueError("layout must be byte or bits")
        if not (0 < self.page_rows <= 2**20 and 0 < self.max_rows < 2**63):
            raise ValueError("invalid page or row capacity")
        if self.base < 0 or self.base + self.max_rows > 1 << (8 * self.index_bytes):
            raise OverflowError("position capacity would wrap")
        self._size = operator.index(budget_bytes)
        entries = self.max_rows // self.page_rows + 1
        self._fixed = self._HEADER + 8 * entries + self.levels * self.page_rows
        if self._size < self._fixed:
            raise CapacityError(
                f"header, directory and tail require {self._fixed} bytes"
            )
        self._arena = bytearray(self._size)
        self._offset = np.frombuffer(
            self._arena, dtype="<u8", count=entries, offset=self._HEADER
        )
        self._tail = np.ndarray(
            (self.levels, self.page_rows),
            np.uint8,
            buffer=self._arena,
            offset=self._HEADER + 8 * entries,
        )
        struct.pack_into(
            "<8sQQQQB32s",
            self._arena,
            0,
            b"POSBANK1",
            self._size,
            self.max_rows,
            self.page_rows,
            self.index_bytes,
            layout == "bits",
            self.base.to_bytes(32, "little"),
        )
        self._offset[0] = self._fixed
        self._n = 0

    def __len__(self):
        return self._n

    @property
    def budget_bytes(self):
        return self._size

    @property
    def used_bytes(self):
        """Charge the whole header, even unused directory entries and unused tail."""
        return int(self._offset[self._n // self.page_rows])

    def _encode(self, rows, codec):
        columns = np.ascontiguousarray(rows.T)
        if self.layout == "bits":
            bits = np.unpackbits(columns[:, :, None], axis=2, bitorder="little")
            columns = np.packbits(bits.transpose(0, 2, 1), axis=2, bitorder="little")
        return codec.compress(columns.tobytes())

    def _page(self, page):
        if page == self._n // self.page_rows:
            return self._tail[:, : self._n % self.page_rows].T.copy()
        a, b = map(int, self._offset[page : page + 2])
        raw = zstd.ZstdDecompressor().decompress(memoryview(self._arena)[a:b])
        data = np.frombuffer(raw, np.uint8)
        if self.layout == "bits":
            bits = np.unpackbits(
                data.reshape(self.levels, 8, -1),
                axis=2,
                count=self.page_rows,
                bitorder="little",
            )
            data = np.packbits(bits.transpose(0, 2, 1), axis=2, bitorder="little")
        return data.reshape(self.levels, self.page_rows).T.copy()

    def append_paths(self, paths):
        """Append contiguous, unique positions. Refuse reordering, gaps and duplicates."""
        rows = _uint8_rows(paths, self.levels)
        self._append(rows, tagged=True)

    def append(self, k, v):
        k, v = _uint8_rows(k, 128), _uint8_rows(v, 128)
        if len(k) != len(v):
            raise ValueError("K and V lengths differ")
        self._append(k, v)

    def _append(self, k, v=None, tagged=False):
        if self._n + len(k) > self.max_rows:
            raise CapacityError("row capacity exceeded")
        if not len(k):
            return
        B = self.page_rows
        page, used = divmod(self._n, B)
        end = self.used_bytes
        work = self._tail[:, :used].T.copy()
        cursor = 0
        compressor = zstd.ZstdCompressor(level=1, write_checksum=True)
        # Only write into uncommitted bytes and unused directory entries until success.
        while cursor < len(k):
            take = min(len(k) - cursor, B - len(work))
            sl = slice(cursor, cursor + take)
            start = self.base + self._n + cursor
            if tagged:
                rows = k[sl]
                if not np.array_equal(
                    rows[:, 256:], position_digits(start, take, self.index_bytes)
                ):
                    raise ValueError(
                        "expected consecutive positions beginning at the next index"
                    )
            else:
                rows = make_paths(
                    k[sl], v[sl], start=start, index_bytes=self.index_bytes
                )
            work = np.concatenate((work, rows)) if len(work) else rows
            cursor += take
            if len(work) == B:
                frame = self._encode(work, compressor)
                if end + len(frame) > self._size:
                    raise CapacityError(f"byte capacity exceeded at page {page}")
                self._arena[end : end + len(frame)] = frame
                end += len(frame)
                page += 1
                self._offset[page] = end
                work = np.empty((0, self.levels), dtype=np.uint8)
        self._tail.fill(0)
        self._tail[:, : len(work)] = work.T
        self._n += len(k)
        struct.pack_into("<Q", self._arena, 96, self._n)

    def iter_paths(self, stop=None):
        """Yield validated positive paths only. stop is an exclusive relative row count."""
        stop = self._n if stop is None else operator.index(stop)
        if not 0 <= stop <= self._n:
            raise ValueError("prefix length outside the occupied range")
        for i in range(0, stop, self.page_rows):
            rows = self._page(i // self.page_rows)[: stop - i]
            if not np.array_equal(
                rows[:, 256:],
                position_digits(self.base + i, len(rows), self.index_bytes),
            ):
                raise ValueError("inconsistent position relation")
            yield rows

    def restore(self, stop=None):
        """Offline ordered reconstruction. The same rows are a multiset with multiplicity."""
        chunks = list(self.iter_paths(stop))
        return (
            np.concatenate(chunks) if chunks else np.empty((0, self.levels), np.uint8)
        )

    def path_mass(self, path):
        """Boolean mass of a proposed full word, including all position bytes."""
        p = np.asarray(path)
        if p.dtype != np.uint8 or p.shape != (self.levels,):
            raise ValueError("expected a single uint8 path")
        index = int.from_bytes(p[256:].tobytes(), "little") - self.base
        if index < 0 or index >= self._n:
            return 0
        page, slot = divmod(index, self.page_rows)
        return int(np.array_equal(self._page(page)[slot], p))

    def log_mass(self, path):
        return 0.0 if self.path_mass(path) else -np.inf

    def attention(self, q, *, stop=None, mode="concat"):
        """One query position, optionally multiple GQA heads. FP64 online Softmax."""
        q = np.asarray(q, np.float64)
        if q.ndim not in (1, 2) or q.shape[-1] != 128 or not np.isfinite(q).all():
            raise ValueError("expected finite q with shape [128] or [heads,128]")
        single = q.ndim == 1
        q = q.reshape(-1, 128)
        if mode not in ("concat", "direct", "slots"):
            raise ValueError("unknown read mode")
        if mode == "slots":
            # Scores by per-level lookup. The position digits have coefficient zero.
            centers = np.nan_to_num(_LOOKUP)
            table = q[:, :, None] * centers[None, None, :]
        peak = np.full((len(q), 1), -np.inf)
        z = np.zeros_like(peak)
        acc = np.zeros_like(q)
        for p in self.iter_paths(stop):
            # Positive paths have log mass 0. All absent paths have log mass -inf.
            if mode == "slots":
                if np.any((p[:, :256] & 127) == 127):
                    raise ValueError("nonfinite KV")
                scores = np.zeros((len(q), len(p)))
                for j in range(128):
                    scores += np.take(table[:, j, :], p[:, j], axis=1)
                scores /= np.sqrt(128.0)
            else:
                scores = (
                    decode_scores(q, p)
                    if mode == "concat"
                    else (q @ _LOOKUP[p[:, :128]].T) / np.sqrt(128.0)
                )
                v = _LOOKUP[p[:, 128:256]]
                if not np.isfinite(v).all():
                    raise ValueError("nonfinite values")
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite logits")
            high = np.maximum(peak, scores.max(axis=1, keepdims=True))
            decay = np.exp(peak - high)
            weights = np.exp(scores - high)
            if mode == "slots":
                # Per-level weighted mass for the 256 V slots. No float KV matrix.
                acc *= decay
                for j in range(128):
                    ids = p[:, 128 + j].astype(np.intp)
                    for h, w in enumerate(weights):
                        acc[h, j] += (
                            np.bincount(ids, weights=w, minlength=256) @ centers
                        )
            else:
                acc = decay * acc + weights @ v
            z = decay * z + weights.sum(axis=1, keepdims=True)
            peak = high
        if not np.all(z > 0):
            raise ValueError("attention needs a nonempty prefix")
        result = acc / z
        return result[0] if single else result
