from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class AnalysisResult:
    alpha_mean: float
    alpha_se: float
    omega_mean: float
    omega_se: float
    C_mean: float
    C_sd: float
    C_ci: tuple[float, float]
    alpha_theory_mean: float
    alpha_theory_ci: tuple[float, float]

class CapacitanceEstimator:
    @staticmethod
    def C(alpha: np.ndarray, omega_d: np.ndarray, L: np.ndarray) -> np.ndarray:
        return 1.0 / (L * (alpha**2 + omega_d**2))

class RingdownAnalyzer:
    def __init__(self, rng_seed: int = 7):
        self.rng = np.random.default_rng(rng_seed)

    @staticmethod
    def alpha_omega_pairs(t_us: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(t_us) < 2:
            return np.array([]), np.array([])
        order = np.argsort(t_us)
        t = t_us[order]
        y = v[order]
        T = np.diff(t) * 1e-6
        T = np.clip(T, 1e-12, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log(np.abs(y[:-1]) / np.abs(y[1:]))
        ok = np.isfinite(d) & (d > 0)
        T = T[ok]; d = d[ok]
        if len(T) == 0:
            return np.array([]), np.array([])
        alpha = d / T
        omega = 2*np.pi / T
        return alpha, omega

    def pooled_estimates(self, alpha_list: list[np.ndarray], omega_list: list[np.ndarray]) -> tuple[float, float, float, float]:
        a = np.concatenate([x for x in alpha_list if x.size > 0]) if alpha_list else np.array([])
        w = np.concatenate([x for x in omega_list if x.size > 0]) if omega_list else np.array([])
        if a.size == 0 or w.size == 0:
            return np.nan, np.nan, np.nan, np.nan
        alpha_mean = float(np.mean(a))
        alpha_se = float(np.std(a, ddof=1)/np.sqrt(a.size)) if a.size > 1 else 0.0
        omega_mean = float(np.mean(w))
        omega_se = float(np.std(w, ddof=1)/np.sqrt(w.size)) if w.size > 1 else 0.0
        return alpha_mean, alpha_se, omega_mean, omega_se

    def estimate_C_with_uncertainty(self,
                                    alpha_mean: float, alpha_se: float,
                                    omega_mean: float, omega_se: float,
                                    L_mu_H: float, L_sd_H: float,
                                    mc: int = 20000) -> tuple[float, float, tuple[float, float]]:
        a_sd = float(max(alpha_se, 1e-12))
        w_sd = float(max(omega_se, 1e-12))
        a_s = np.clip(self.rng.normal(alpha_mean, a_sd, mc), 1e-16, None)
        w_s = np.clip(self.rng.normal(omega_mean, w_sd, mc), 1e-16, None)
        if L_sd_H > 0:
            L_s = np.clip(self.rng.normal(L_mu_H, L_sd_H, mc), 1e-16, None)
        else:
            L_s = np.full(mc, max(L_mu_H, 1e-16), float)
        C_s = 1.0 / (L_s * (a_s**2 + w_s**2))
        return float(np.mean(C_s)), float(np.std(C_s, ddof=1)), (float(np.percentile(C_s, 2.5)), float(np.percentile(C_s, 97.5)))

    def theory_alpha_from_RL(self, R_ohm: float, L_mu_H: float, L_sd_H: float, mc: int = 20000) -> tuple[float, tuple[float, float]]:
        if L_sd_H > 0:
            L_s = np.clip(self.rng.normal(L_mu_H, L_sd_H, mc), 1e-16, None)
            a_s = R_ohm / (2.0 * L_s)
            return float(np.mean(a_s)), (float(np.percentile(a_s, 2.5)), float(np.percentile(a_s, 97.5)))
        a = R_ohm / (2.0 * max(L_mu_H, 1e-16))
        return a, (a, a)
