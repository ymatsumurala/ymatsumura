from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks, savgol_filter


@dataclass
class PeakFinderConfig:
    smooth_win_us: float = 0.05     # Savitzky–Golay window in µs
    smooth_poly: int = 2
    init_min_sep_us: float = 0.40   # min separation between peaks (µs)
    init_prom_abs: float = 0.01     # absolute min prominence (V)
    k_sigma: float = 3.0            # sigma multiplier for data-driven prom
    dedup_within_us: float = 0.05   # merge peaks closer than this (µs)
    relax_steps: int = 6
    relax_prom: float = 0.7
    relax_sep: float = 0.85
    only_positive: bool = True


class PeakFinder:
    def __init__(self, cfg: PeakFinderConfig | None = None):
        self.cfg = cfg or PeakFinderConfig()

    @staticmethod
    def _robust_sigma(x: np.ndarray) -> float:
        m = np.median(x)
        mad = np.median(np.abs(x - m))
        return float(1.4826 * mad)

    @staticmethod
    def _dedup(t_us: np.ndarray, y: np.ndarray, idxs: list[int], within_us: float) -> list[int]:
        if len(idxs) <= 1:
            return idxs
        idxs = sorted(idxs, key=lambda k: t_us[k])
        keep: list[int] = []
        cur = idxs[0]
        for k in idxs[1:]:
            if (t_us[k] - t_us[cur]) < within_us:
                cur = cur if y[cur] >= y[k] else k
            else:
                keep.append(cur)
                cur = k
        keep.append(cur)
        return keep

    def find(self,
             t_us: np.ndarray,
             v: np.ndarray,
             target_peaks: int = 4,
             force_early_first: bool = False,
             early_window_us: float = 0.25) -> list[int]:
        """Return indices (into t_us, v) of selected peaks within a section."""
        if len(t_us) < 5:
            return []

        dt_us = float(np.median(np.diff(t_us)))
        win = max(5, int(round(self.cfg.smooth_win_us / dt_us)) | 1)

        # Smooth
        win_len = min(win, (len(v)//2)*2 + 1)
        poly = min(self.cfg.smooth_poly, max(1, (min(win, len(v)) - 1)))
        v_s = savgol_filter(v, window_length=win_len, polyorder=poly)

        sigma = self._robust_sigma(v_s)
        min_prom = max(self.cfg.init_prom_abs, self.cfg.k_sigma * sigma)
        min_sep = self.cfg.init_min_sep_us

        for _ in range(self.cfg.relax_steps):
            dist = max(1, int(round(min_sep / dt_us)))
            idx, _ = find_peaks(v_s, prominence=min_prom, distance=dist)
            if self.cfg.only_positive:
                idx = np.array([k for k in idx if v_s[k] > 0], dtype=int)

            idx = self._dedup(t_us, v_s, list(idx), self.cfg.dedup_within_us)
            idx = sorted(idx, key=lambda k: t_us[k])

            if force_early_first and len(idx) > 0:
                early = [k for k in idx if (t_us[k] - t_us[0]) <= early_window_us]
                if early:
                    first = early[0]
                    idx = [first] + [k for k in idx if k != first]

            if len(idx) >= target_peaks:
                return idx[:target_peaks]

            # relax thresholds a bit and try again
            min_prom *= self.cfg.relax_prom
            min_sep *= self.cfg.relax_sep

        # return whatever we got (maybe 0..target-1)
        return idx[:target_peaks] if len(idx) else []
