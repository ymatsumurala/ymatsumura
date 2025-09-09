#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# from ringdown import PeakFinder, PeakFinderConfig, Sectionizer, RingdownAnalyzer
from ringdown.peak_finder import PeakFinder, PeakFinderConfig
from ringdown.sectionizer import Sectionizer
from ringdown.analyzer import RingdownAnalyzer

def load_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, skiprows=1)
    df.columns = ["Time (s)", "Voltage 1 (V)", "Voltage 2 (V)"]
    df.dropna(inplace=True)
    t_us = df["Time (s)"].to_numpy() * 1e6
    v = df["Voltage 2 (V)"].to_numpy()
    return t_us, v


def main():
    ap = argparse.ArgumentParser(description="Ringdown/peak-based attenuation + C estimator")
    ap.add_argument("--csv", required=True, help="CSV path (Time (s), V1, V2). Uses V2.")
    ap.add_argument("--section_us", type=float, default=5.0, help="Section width in µs (default 5)")
    ap.add_argument("--R", type=float, required=True, help="Series R (ohms)")
    ap.add_argument("--L_mu", type=float, required=True, help="Inductance mean (henries)")
    ap.add_argument("--L_sd", type=float, default=0.0, help="Inductance 1σ (henries)")
    ap.add_argument("--peaks", type=int, default=4, help="Peaks per section to keep (default 4)")
    ap.add_argument("--plot", action="store_true", help="Show quick plot around t=0")
    args = ap.parse_args()

    t_us, v = load_csv(args.csv)

    # Build sections
    sect = Sectionizer(section_width_us=args.section_us)
    bounds = sect.sections(t_us)

    # Peak picking
    pf = PeakFinder(PeakFinderConfig())
    picked_t, picked_v = [], []
    alpha_list, omega_list = [], []
    print(f"Found {len(bounds)} sections")
    for (a, b) in bounds:
        aa, bb = sect.adjust_bounds(a, b)
        mask = (t_us >= aa) & (t_us < bb)
        t_sec = t_us[mask]
        v_sec = v[mask]
        if len(t_sec) < 5:
            continue
        force_first = (a >= 0.0)
        idxs = pf.find(t_sec, v_sec, target_peaks=args.peaks, force_early_first=force_first, early_window_us=0.25)
        if not idxs:
            continue
        tpk = t_sec[idxs]; vpk = v_sec[idxs]
        picked_t.extend(tpk.tolist()); picked_v.extend(vpk.tolist())

        # alpha/omega pairs for this section
        ana = RingdownAnalyzer()
        a_i, w_i = ana.alpha_omega_pairs(tpk, vpk)
        if a_i.size: alpha_list.append(a_i)
        if w_i.size: omega_list.append(w_i)

    ana = RingdownAnalyzer()
    alpha_mean, alpha_se, omega_mean, omega_se = ana.pooled_estimates(alpha_list, omega_list)

    if not np.isfinite(alpha_mean) or not np.isfinite(omega_mean):
        print("Not enough peak pairs to estimate alpha/omega_d.")
        return

    C_mean, C_sd, C_ci = ana.estimate_C_with_uncertainty(alpha_mean, alpha_se, omega_mean, omega_se,
                                                         args.L_mu, args.L_sd, mc=20000)
    a_th_mu, a_th_ci = ana.theory_alpha_from_RL(args.R, args.L_mu, args.L_sd, mc=20000)

    print("\n===== RESULTS =====")
    print(f"alpha (pooled mean): {alpha_mean:.6g} 1/s  (SE {alpha_se:.3g})")
    print(f"omega_d (pooled mean): {omega_mean:.6g} rad/s  (SE {omega_se:.3g})")
    print(f"C estimate: {C_mean:.6g} F  (±{C_sd:.3g} SD), 95% CI [{C_ci[0]:.6g}, {C_ci[1]:.6g}]")
    print(f"alpha_theory = R/(2L): mean {a_th_mu:.6g} 1/s, 95% ~ [{a_th_ci[0]:.6g}, {a_th_ci[1]:.6g}]")

    if args.plot:
        # simple zoom near 0
        zero_idx = np.argmax(t_us > 0)
        N = 1000
        a = max(zero_idx - N, 0)
        b = min(zero_idx + N, len(t_us))
        plt.figure(figsize=(12,6))
        plt.plot(t_us[a:b], v[a:b], label="V2", lw=1.2)
        if picked_t:
            plt.plot(picked_t, picked_v, "ro", ms=6, label="peaks")
        for (x0, _) in bounds:
            plt.axvline(x0, color='gray', ls=':', lw=0.6)
        plt.axvline(0, color='gray', ls='--', label="t=0")
        plt.xlabel("time (µs)"); plt.ylabel("voltage (V)")
        plt.title("Sections + picked peaks")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
