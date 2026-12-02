"""Exact dense categories for a fixed CPU catalogue and versioned linear heads."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import struct
import time

import numpy as np
import torch

from cached_baselines import score
from canonical_refresh import NORM_LIMIT

def cpu_autocast_enabled():
    try:
        return torch.is_autocast_enabled("cpu")
    except TypeError:
        return torch.is_autocast_cpu_enabled()


_U32 = 2.0 ** -24
_U64 = 2.0 ** -53
_ABSOLUTE_ERROR = 2.0 ** -32
_MAX_WIDTH = 2 ** 16


@dataclass(frozen=True)
class _HeadBounds:
    effective: np.ndarray
    norms: np.ndarray
    errors: np.ndarray
    version: str = ""

    @property
    def nbytes(self):
        return sum(array.nbytes for array in (self.effective, self.norms, self.errors))


@dataclass(frozen=True)
class _Anchor:
    bank: object
    head: _HeadBounds
    labels: torch.Tensor


@dataclass(frozen=True)
class MarginIndex:
    """A bank-local anchor and sorted gap/row arrays for its winning classes."""

    _anchor: _Anchor
    _gaps: np.ndarray
    _rows: np.ndarray
    _offsets: np.ndarray

    @property
    def anchor_version(self):
        return self._anchor.head.version

    @property
    def nbytes(self):
        """Persistent numerical payload, excluding the shared descriptor bank."""
        return (self._anchor.head.nbytes + self._anchor.labels.nbytes
                + self._gaps.nbytes + self._rows.nbytes + self._offsets.nbytes)

    def _dirty(self, limits):
        parts = []
        for limit, start, stop in zip(limits, self._offsets[:-1], self._offsets[1:]):
            # Right insertion sends threshold equality and old ties to scoring.
            size = self._gaps[start:stop].searchsorted(limit, side="right")
            if size:
                parts.append(self._rows[start:start + size])
        if not parts:
            return np.empty(0, dtype=np.int64)
        rows = np.concatenate(parts)
        rows.sort()
        return rows


@dataclass(frozen=True)
class RefreshResult:
    labels: torch.Tensor
    dirty: int
    sparse_rows: int
    reference_rows: int
    reference_batches: int

    @property
    def certified(self):
        return len(self.labels) - self.dirty


def _norm_columns(values):
    return np.sqrt(np.einsum("dc,dc->c", values, values))


def _guarded_math():
    return (torch.get_float32_matmul_precision() == "highest"
            and not cpu_autocast_enabled())


def _head_bounds(head, width, classes, *, fingerprint=False):
    weight = head.get("weight")
    key = head.get("class_order")
    if (head.get("kind") != "linear" or not isinstance(key, (tuple, list)) or tuple(key) != classes
            or not isinstance(weight, torch.Tensor)
            or weight.shape != (width, len(classes))
            or weight.device.type != "cpu" or weight.dtype != torch.float32
            or weight.layout != torch.strided):
        return None
    try:
        scale64 = float(head.get("scale"))
    except (TypeError, ValueError, OverflowError):
        return None
    if not 2.0 ** -32 <= scale64 <= 2.0 ** 32:
        return None
    # The production PyTorch scalar multiply casts the scale to the tensor dtype.
    scale = float(np.float32(scale64))
    raw = weight.detach().numpy()
    max_abs = np.abs(raw).max()
    if not max_abs <= 2.0 ** 40:
        return None
    effective = raw.astype(np.float64) * scale
    norms = _norm_columns(effective)
    count = 2 * width + 4
    gamma = (count * _U32) / (1 - count * _U32)
    relative = 16 * (width + 2) * _U64
    errors = (1 + relative) * gamma * NORM_LIMIT * norms + _ABSOLUTE_ERROR
    version = ""
    if fingerprint:
        identity = repr((classes, weight.shape, weight.dtype)).encode()
        hasher = sha256(identity + struct.pack(">d", scale64))
        hasher.update(raw.tobytes())
        version = hasher.hexdigest()
    return _HeadBounds(effective, norms, errors, version)


def _limits(old, new, method):
    delta = new.effective - old.effective
    error = old.errors + new.errors
    if method == "centered":
        # Any common centre is valid, including the rounded mean used here.
        radius = NORM_LIMIT * _norm_columns(delta - delta.mean(axis=1, keepdims=True)) + error
        largest = int(radius.argmax())
        runner_up = np.max(np.delete(radius, largest))
        limits = radius + radius[largest]
        limits[largest] = radius[largest] + runner_up
    elif method == "pair":
        # Stream one winning class at a time, with no C x C x d allocation.
        limits = np.empty_like(error)
        for winner in range(len(error)):
            pair = NORM_LIMIT * _norm_columns(delta[:, [winner]] - delta) + error
            pair[winner] = -np.inf
            limits[winner] = error[winner] + pair.max()
    else:
        raise ValueError(f"Unknown bound {method!r}.")
    # Cover rounding in effective deltas, norms, sums and comparisons in binary64.
    size = float(old.norms.max() + new.norms.max())
    padding = 128 * (delta.shape[0] + delta.shape[1] + 2) * _U64 * NORM_LIMIT * size
    return np.nextafter(limits + padding, np.inf)


def _gaps(values):
    array = values.numpy()
    gap = np.subtract(array[:, 0], array[:, 1], dtype=np.float64)
    return np.nextafter(gap, -np.inf)


def _record(profile, stage, start):
    if profile is None:
        return 0
    end = time.perf_counter_ns()
    if stage is not None:
        profile[stage] = profile.get(stage, 0) + end - start
    return end


class CategoryArchive:
    """An owned, ordered descriptor snapshot with a fixed reference batch layout.

    Heads declare their column order through the `class_order` key, in addition
    to the fields consumed by cached_baselines.score. They are immutable for
    the duration of a call. Every refresh compares against the same anchor
    captured by build_index. An anchor change requires a fresh index.
    """

    def __init__(self, descriptors, classes, *, batch_size=2048):
        if descriptors.ndim != 2 or descriptors.layout != torch.strided or batch_size < 1:
            raise ValueError("A strided descriptor matrix and positive batch size are required.")
        self._x = descriptors.detach().clone(memory_format=torch.contiguous_format)
        self._classes = tuple(classes)
        if len(set(self._classes)) != len(self._classes):
            raise ValueError("Class identities must be distinct in catalogue order.")
        self._batch = batch_size
        self._token = object()

    def _slices(self, count):
        for start in range(0, count, self._batch):
            yield slice(start, min(start + self._batch, count))

    def _valid_bank(self):
        x = self._x
        if (x.device.type != "cpu" or x.dtype != torch.float32
                or not 0 < x.shape[1] <= _MAX_WIDTH or len(self._classes) < 2):
            return False
        relative = 16 * (x.shape[1] + 2) * _U64
        for block in self._slices(len(x)):
            values = x[block].numpy().astype(np.float64)
            norms2 = np.einsum("ij,ij->i", values, values)
            if not np.all((1 + relative) * norms2 <= NORM_LIMIT ** 2):
                return False
        return True

    def _scores(self, head, block):
        return score(head, self._x[block])

    @torch.no_grad()
    def rescore(self, head):
        """Batch-score all classes and emit the reference argmax in bank order."""
        n = len(self._x)
        if n <= self._batch:
            return self._scores(head, slice(0, n)).argmax(1)
        labels = torch.empty(n, dtype=torch.int64, device=self._x.device)
        for block in self._slices(n):
            labels[block] = self._scores(head, block).argmax(1)
        return labels

    @torch.no_grad()
    def _cache(self, parent):
        if not _guarded_math() or not self._valid_bank():
            return None
        head = _head_bounds(parent, self._x.shape[1], self._classes, fingerprint=True)
        if head is None:
            return None
        labels = torch.empty(len(self._x), dtype=torch.int64)
        gaps = np.empty(len(self._x), dtype=np.float64)
        for block in self._slices(len(self._x)):
            logits = self._scores(parent, block)
            labels[block] = logits.argmax(1)
            gaps[block] = _gaps(logits.topk(2, dim=1).values)
        return _Anchor(self._token, head, labels), gaps

    @staticmethod
    def _index(cache):
        if cache is None:
            return None
        anchor, gaps = cache
        labels = anchor.labels.numpy()
        rows = np.lexsort((gaps, labels))
        offsets = labels[rows].searchsorted(np.arange(len(anchor.head.errors) + 1))
        sorted_gaps = gaps[rows]
        for array in (offsets, sorted_gaps, rows):
            array.setflags(write=False)
        return MarginIndex(anchor, sorted_gaps, rows, offsets)

    def build_index(self, parent):
        """Read reference scores and build a new anchor, including all gaps."""
        return self._index(self._cache(parent))

    def _full_result(self, head, dirty, profile):
        start = _record(profile, None, 0)
        labels = self.rescore(head)
        _record(profile, "reference_score_output", start)
        n = len(labels)
        return RefreshResult(labels, dirty, 0, n, math.ceil(n / self._batch))

    def _apply(self, anchor, updated, updated_bounds, dirty, profile):
        n = len(self._x)
        if len(dirty) == n:
            return self._full_result(updated, n, profile)
        result = torch.empty(len(dirty), dtype=torch.int64)
        ambiguous = []
        # Between two FP32 score evaluations, each of two logits can change
        # by at most twice the envelope. Reuse sparse argmax only above that.
        ambiguity_limit = np.nextafter(4 * updated_bounds.errors.max(), np.inf)
        dirty_ids = torch.from_numpy(dirty)
        for part in self._slices(len(dirty)):
            start = _record(profile, None, 0)
            picked = self._x.index_select(0, dirty_ids[part])
            start = _record(profile, "descriptor_gather", start)
            logits = score(updated, picked)
            start = _record(profile, "sparse_score", start)
            values, classes = logits.topk(2, dim=1)
            result[part] = classes[:, 0]
            gap = _gaps(values)
            near = ~((gap > ambiguity_limit) & np.isfinite(gap))
            if np.any(near):
                ambiguous.append(dirty[part][near] // self._batch)
            _record(profile, "sparse_argmax_guard", start)
        reference_rows, reference_batches = 0, 0
        if ambiguous:
            start = _record(profile, None, 0)
            for block in np.unique(np.concatenate(ambiguous)):
                lo = int(block) * self._batch
                hi = min(lo + self._batch, n)
                first, last = dirty.searchsorted([lo, hi])
                exact = self._scores(updated, slice(lo, hi)).argmax(1)
                result[first:last] = exact[dirty_ids[first:last] - lo]
                reference_rows += hi - lo
                reference_batches += 1
            _record(profile, "reference_repair", start)
        start = _record(profile, None, 0)
        labels = anchor.labels.clone()
        labels.index_copy_(0, dirty_ids, result)
        _record(profile, "label_copy_write", start)
        return RefreshResult(labels, len(dirty), len(dirty), reference_rows, reference_batches)

    @torch.no_grad()
    def refresh(self, index, updated, *, method="centered", profile=None):
        """Emit exact categories, using full scoring for an unusable certificate."""
        if index is None or index._anchor.bank is not self._token or not _guarded_math():
            return self._full_result(updated, len(self._x), profile)
        start = _record(profile, None, 0)
        bounds = _head_bounds(updated, self._x.shape[1], self._classes)
        if bounds is None:
            return self._full_result(updated, len(self._x), profile)
        start = _record(profile, "target_bound_inputs", start)
        limits = _limits(index._anchor.head, bounds, method)
        start = _record(profile, "thresholds", start)
        dirty = index._dirty(limits)
        _record(profile, "gap_lookup_dirty_rows", start)
        return self._apply(index._anchor, updated, bounds, dirty, profile)
