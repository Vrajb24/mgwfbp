"""AllreduceLookup with linear-interp inside / parametric extrapolation outside,
plus hard validation that fails fast on degenerate input.

Replaces the v5 monotonization rule which silently corrupted the lookup whenever
a single Phase A outlier landed at a small size.  See ~/MGWFBP_LOOKUP_VERIFICATION.md
for the full diagnosis.

Behavior:
  - get_time(size) inside the measured size range: linear interpolation
    between adjacent measured points.
  - get_time(size) outside: parametric extrapolation as
        time = max(latency_floor, alpha + beta * bytes)
    where (alpha, beta) are fit by least squares to entries with
    size >= 256 KB (the bandwidth-bound regime).
  - construct-time validation: raises if the lookup is degenerate
    (bandwidth ratio too low, or > half the entries clamped to one value).
"""
import bisect
from collections import Counter


class LookupValidationError(RuntimeError):
    """Raised when the constructed lookup is degenerate enough that the DP
    will produce nonsense.  Caller should abort and re-measure."""


class AllreduceLookup:
    BW_FIT_MIN_BYTES = 256 * 1024   # entries below this are not used in the fit
    BANDWIDTH_RATIO_MIN = 50.0       # 128MB time should be >= 50x 1KB time
    MAX_CLUSTER_FRAC = 0.5           # >50% identical times => degenerate

    def __init__(self, entries, validate=True):
        """entries: iterable of (size_bytes, time_ms) tuples."""
        if not entries:
            raise LookupValidationError('lookup constructed with no entries')

        self.entries = sorted(entries, key=lambda x: x[0])
        self.sizes = [s for s, _ in self.entries]
        self.times = {s: t for s, t in self.entries}

        # Fit time = alpha + beta * bytes over the bandwidth-bound regime
        bw_pts = [(s, t) for s, t in self.entries if s >= self.BW_FIT_MIN_BYTES]
        if len(bw_pts) >= 2:
            self.alpha, self.beta = self._least_squares_fit(bw_pts)
            if self.beta < 0:
                self.beta = 0  # bandwidth can't be negative
        else:
            # Not enough big-size points to fit a slope; assume flat at the
            # largest measurement.
            self.alpha = self.entries[-1][1] if self.entries else 0
            self.beta = 0

        all_times = [t for _, t in self.entries]
        self.latency_floor = min(all_times) if all_times else 0
        self.max_measured_time = max(all_times) if all_times else 0

        if validate:
            self._validate()

    @staticmethod
    def _least_squares_fit(points):
        """Return (alpha, beta) for time = alpha + beta * size that minimizes
        sum-squared-error.  Pure Python (no numpy)."""
        n = len(points)
        sum_x = sum(s for s, _ in points)
        sum_y = sum(t for _, t in points)
        sum_xx = sum(s * s for s, _ in points)
        sum_xy = sum(s * t for s, t in points)
        denom = n * sum_xx - sum_x * sum_x
        if denom == 0:
            return sum_y / n, 0.0
        beta = (n * sum_xy - sum_x * sum_y) / denom
        alpha = (sum_y - beta * sum_x) / n
        return alpha, beta

    def _validate(self):
        """Hard check that the lookup is sane.  Raises LookupValidationError
        on degenerate input."""
        if len(self.entries) < 2:
            raise LookupValidationError(
                f'lookup has only {len(self.entries)} entry; need >= 2')

        # Check 1: bandwidth-ratio
        small = self.get_time(1024, _bypass_validate=True)        # 1 KB
        large = self.get_time(128 * 1024 * 1024, _bypass_validate=True)  # 128 MB
        ratio = large / max(small, 0.001)
        if ratio < self.BANDWIDTH_RATIO_MIN:
            raise LookupValidationError(
                f'lookup bandwidth ratio 128MB/1KB = {ratio:.1f}x '
                f'(expected >= {self.BANDWIDTH_RATIO_MIN}x). '
                f'Phase C is likely corrupted. Entries: {self.entries}')

        # Check 2: max-cluster fraction (catches monotonization-style flat lookups)
        cluster_count = Counter(t for _, t in self.entries).most_common(1)[0][1]
        if cluster_count > len(self.entries) * self.MAX_CLUSTER_FRAC:
            raise LookupValidationError(
                f'{cluster_count}/{len(self.entries)} entries clamped to the same '
                f'value; lookup is degenerate. Entries: {self.entries}')

    def get_time(self, size_bytes, _bypass_validate=False):
        """Linear interp inside [min_size, max_size]; parametric outside."""
        if size_bytes <= 0:
            return 0.0
        # Exact hit
        if size_bytes in self.times:
            return self.times[size_bytes]
        # Inside measured range: linear interp between adjacent points
        if self.sizes[0] <= size_bytes <= self.sizes[-1]:
            idx = bisect.bisect_left(self.sizes, size_bytes)
            s1, s2 = self.sizes[idx - 1], self.sizes[idx]
            t1, t2 = self.times[s1], self.times[s2]
            return t1 + (size_bytes - s1) / (s2 - s1) * (t2 - t1)
        # Outside: parametric extrapolation, never below latency floor
        return max(self.latency_floor, self.alpha + self.beta * size_bytes)

    def to_dict(self):
        """Serializable form."""
        return {
            'entries': [{'size_bytes': s, 'time_ms': t} for s, t in self.entries],
            'parametric_fit': {
                'alpha_ms': self.alpha,
                'beta_ms_per_byte': self.beta,
                'latency_floor_ms': self.latency_floor,
            },
        }
