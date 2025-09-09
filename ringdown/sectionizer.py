from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Sectionizer:
    section_width_us: float = 5.0
    zero_cut_neg_us: float = 0.06
    zero_cut_pos_us: float = 0.02

    def sections(self, t_us: np.ndarray) -> list[tuple[float, float]]:
        t_min = float(np.min(t_us))
        t_max = float(np.max(t_us))
        n0 = int(np.floor(t_min / self.section_width_us))
        n1 = int(np.ceil(t_max / self.section_width_us))
        edges = (np.arange(n0, n1 + 1, dtype=float)) * self.section_width_us
        if (t_min < 0.0) and (t_max > 0.0) and not np.isclose(edges, 0.0).any():
            edges = np.sort(np.append(edges, 0.0))
        return [(float(edges[i]), float(edges[i+1])) for i in range(len(edges)-1)]

    def adjust_bounds(self, a: float, b: float) -> tuple[float, float]:
        # apply asymmetric cut only to sections entirely on one side of 0
        if b <= 0:
            return a, min(b, -self.zero_cut_neg_us)
        if a >= 0:
            return max(a, self.zero_cut_pos_us), b
        return a, b
