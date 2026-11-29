"""Terminal reporting and side-by-side configuration comparison tables."""

from typing import List

from mode_algorithms import find_degenerate_modes
from waveguide_physics import WaveguideCase


def print_full_terminal_report(case: WaveguideCase) -> None:
    """Print every required Task E output cleanly in the terminal."""
    te_list = [m.label for m in case.raw_modes if m.mode_type == "TE"]
    tm_list = [m.label for m in case.raw_modes if m.mode_type == "TM"]
    propagating = [m for m in case.sorted_modes if m.status == "Propagating"]
    dominant = case.sorted_modes[0]
    first_five = case.sorted_modes[:5]
    degenerates = find_degenerate_modes(case.sorted_modes)

    print("\n" + "=" * 96)
    print(
        f"FULL REPORT — CONFIGURATION #{case.case_no}: "
        f"a={case.a_mm} mm, b={case.b_mm} mm, eps_r={case.eps_r}, "
        f"f={case.f_ghz} GHz, L={case.length_mm} mm, m_max={case.m_max}, n_max={case.n_max}"
    )
    print("=" * 96)
    print(f"Generated TE Modes ({len(te_list)}) : {', '.join(te_list)}")
    print(f"Generated TM Modes ({len(tm_list)}) : {', '.join(tm_list)}")
    print(f"Dominant Mode                : {dominant.label} (fc = {dominant.fc_ghz:.4f} GHz)")
    print(
        "First Five Modes (Ascending) : "
        + ", ".join(f"{m.label} ({m.fc_ghz:.4f} GHz)" for m in first_five)
    )
    if degenerates:
        print(
            "Identical/Near-Identical fc  : "
            + ", ".join(
                f"{a.label}&{b.label} ({a.fc_ghz:.4f} GHz)" for a, b, _ in degenerates
            )
        )
    else:
        print("Identical/Near-Identical fc  : None")

    print(f"Total Propagating Modes      : {len(propagating)}")
    if propagating:
        highest_vp = max(propagating, key=lambda m: m.v_phase_m_s or 0.0)
        lowest_vg = min(propagating, key=lambda m: m.v_group_m_s or float("inf"))
        print(
            f"Highest Phase Velocity (vp)  : {highest_vp.label} "
            f"({highest_vp.v_phase_m_s:.3e} m/s)"
        )
        print(
            f"Lowest Group Velocity (vg)   : {lowest_vg.label} "
            f"({lowest_vg.v_group_m_s:.3e} m/s)"
        )
    else:
        print("Propagation Extremes         : None (all modes evanescent)")

    print("\n--- ASCENDING CUTOFF FREQUENCY & PROPAGATION STATUS TABLE ---")
    print(
        f"{'Rank':<5} {'Mode':<6} {'fc(GHz)':<10} {'Status':<13} {'beta(rad/m)':<13} "
        f"{'vp(m/s)':<12} {'vg(m/s)':<12} {'Z_TE(Ohm)':<11} {'Z_TM(Ohm)':<11}"
    )
    print("-" * 96)
    for idx, m in enumerate(case.sorted_modes, start=1):
        if m.status == "Propagating":
            print(
                f"{idx:<5} {m.label:<6} {m.fc_ghz:<10.4f} {m.status:<13} "
                f"{m.beta_rad_m:<13.2f} {m.v_phase_m_s:<12.3e} "
                f"{m.v_group_m_s:<12.3e} {m.z_te_ohm:<11.2f} {m.z_tm_ohm:<11.2f}"
            )
        else:
            print(
                f"{idx:<5} {m.label:<6} {m.fc_ghz:<10.4f} {m.status:<13} "
                f"{'--':<13} {'--':<12} {'--':<12} {'--':<11} {'--':<11}"
            )

    print(f"\n--- TWO-PORT S-PARAMETER TABLE (Length L = {case.length_mm} mm) ---")
    print(
        f"{'Mode':<6} {'Status':<13} {'|S11|':<10} {'|S21|':<10} "
        f"{'|S21| (dB)':<13} {'∠S21 (deg)':<12}"
    )
    print("-" * 70)
    for m in case.sorted_modes:
        s21_db_str = f"{m.s21_db:.2f}" if m.s21_db > -200 else "< -200"
        print(
            f"{m.label:<6} {m.status:<13} {m.s11_mag:<10.4f} {m.s21_mag:<10.4f} "
            f"{s21_db_str:<13} {m.s21_deg:<12.2f}"
        )
    print("-" * 70)


def print_comparison_table(cases: List[WaveguideCase]) -> None:
    """Always print a dynamically aligned side-by-side comparison table."""
    if not cases:
        print("\n[Info] No valid configurations to compare.")
        return

    c1 = cases[0].summary
    c2 = cases[1].summary if len(cases) >= 2 else {k: "N/A (Single Run)" for k in c1}

    metric_w = max(len("Metric"), *(len(k) for k in c1)) + 2
    col1_w = max(len("Configuration #1"), *(len(v) for v in c1.values())) + 2
    col2_w = max(len("Configuration #2"), *(len(v) for v in c2.values())) + 2
    total_w = metric_w + col1_w + col2_w

    print("\n" + "=" * total_w)
    print("SIDE-BY-SIDE COMPARISON OF WAVEGUIDE CONFIGURATIONS")
    print("=" * total_w)
    print(
        f"{'Metric':<{metric_w}}{'Configuration #1':<{col1_w}}{'Configuration #2':<{col2_w}}"
    )
    print("-" * total_w)
    for key in c1:
        print(f"{key:<{metric_w}}{c1[key]:<{col1_w}}{c2[key]:<{col2_w}}")
    print("=" * total_w)

