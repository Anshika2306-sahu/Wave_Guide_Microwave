"""Rectangular Waveguide Analyzer CLI entry point and interactive configuration builder."""

from typing import List, Optional

from mode_algorithms import (
    filter_below_frequency,
    filter_in_range,
    find_degenerate_modes,
    merge_sort_modes,
    search_by_label,
)
from reporting import print_comparison_table, print_full_terminal_report
from visualization import plot_direct_comparison_suite, run_sorting_benchmark
from waveguide_physics import (
    WaveguideCase,
    compute_propagation_and_s_params,
    generate_modes,
)


def get_positive_float(prompt: str) -> float:
    while True:
        try:
            val = float(input(prompt).strip())
            if val > 0:
                return val
            print("  [Error] Value must be greater than 0.")
        except ValueError:
            print("  [Error] Please enter a valid number.")


def get_non_negative_int(prompt: str) -> int:
    while True:
        try:
            val = int(input(prompt).strip())
            if val >= 0:
                return val
            print("  [Error] Index must be 0 or greater.")
        except ValueError:
            print("  [Error] Please enter a valid integer.")


def build_configuration(case_no: int) -> Optional[WaveguideCase]:
    """Collect inputs for one configuration, run search/filter queries, and print report."""
    print("\n" + "=" * 90)
    print(f"ENTER PARAMETERS FOR WAVEGUIDE CONFIGURATION #{case_no}")
    print("=" * 90)

    a_mm = get_positive_float("Enter broad dimension a (mm): ")
    b_mm = get_positive_float("Enter narrow dimension b (mm): ")
    eps_r = get_positive_float("Enter relative permittivity eps_r (e.g., 1.0 air, 2.08 PTFE): ")
    f_ghz = get_positive_float("Enter operating frequency f (GHz): ")
    length_mm = get_positive_float("Enter waveguide section length L for S-params (mm): ")
    m_max = get_non_negative_int("Enter maximum mode index m_max: ")
    n_max = get_non_negative_int("Enter maximum mode index n_max: ")

    raw_modes = generate_modes(a_mm, b_mm, m_max, n_max, eps_r)
    if not raw_modes:
        print("No valid modes generated (ensure m_max + n_max >= 1).")
        return None

    sorted_modes = merge_sort_modes(raw_modes)
    compute_propagation_and_s_params(sorted_modes, f_ghz, eps_r, length_mm)

    propagating = [m for m in sorted_modes if m.status == "Propagating"]
    dominant = sorted_modes[0]
    degenerates = find_degenerate_modes(sorted_modes)
    deg_text = (
        ", ".join(f"{a.label}&{b.label} ({a.fc_ghz:.4f} GHz)" for a, b, _ in degenerates)
        if degenerates
        else "None"
    )

    if propagating:
        highest_vp = max(propagating, key=lambda m: m.v_phase_m_s or 0.0)
        lowest_vg = min(propagating, key=lambda m: m.v_group_m_s or float("inf"))
        vp_str = f"{highest_vp.label} ({highest_vp.v_phase_m_s:.3e} m/s)"
        vg_str = f"{lowest_vg.label} ({lowest_vg.v_group_m_s:.3e} m/s)"
    else:
        vp_str = "None"
        vg_str = "None"

    summary = {
        "Dimensions a x b (mm)": f"{a_mm} x {b_mm}",
        "Permittivity (eps_r)": f"{eps_r}",
        "Operating Frequency (GHz)": f"{f_ghz}",
        "Section Length L (mm)": f"{length_mm}",
        "Mode Limits (m_max, n_max)": f"({m_max}, {n_max})",
        "Dominant Mode (fc)": f"{dominant.label} ({dominant.fc_ghz:.4f} GHz)",
        "First Five Modes": ", ".join(m.label for m in sorted_modes[:5]),
        "Propagating Modes": f"{len(propagating)} ({', '.join(m.label for m in propagating) or 'None'})",
        "Degenerate Pairs": deg_text,
        "Highest vp (Propagating)": vp_str,
        "Lowest vg (Propagating)": vg_str,
        f"Dominant |S21| (L={length_mm}mm)": f"{dominant.s21_mag:.4f} ({dominant.s21_db:.2f} dB)",
    }

    case = WaveguideCase(
        case_no=case_no,
        a_mm=a_mm,
        b_mm=b_mm,
        eps_r=eps_r,
        f_ghz=f_ghz,
        length_mm=length_mm,
        m_max=m_max,
        n_max=n_max,
        raw_modes=raw_modes,
        sorted_modes=sorted_modes,
        summary=summary,
    )

    print_full_terminal_report(case)

    print("\n--- SEARCH & FILTERING ---")
    target = input("Enter mode label to search (e.g., TE10, TM11): ").strip()
    found = search_by_label(sorted_modes, target)
    if found:
        print(f"  [Match] {found.label}: fc = {found.fc_ghz:.4f} GHz, Status = {found.status}")
    else:
        print(f"  [Not Found] Mode '{target}' not within m_max={m_max}, n_max={n_max}.")

    below_modes = filter_below_frequency(sorted_modes, f_ghz)
    print(
        f"  Modes with fc < {f_ghz} GHz ({len(below_modes)}): "
        + (", ".join(m.label for m in below_modes) if below_modes else "None")
    )

    low_f = get_positive_float("Enter lower cutoff frequency bound (GHz): ")
    high_f = get_positive_float("Enter upper cutoff frequency bound (GHz): ")
    if low_f > high_f:
        low_f, high_f = high_f, low_f
    range_modes = filter_in_range(sorted_modes, low_f, high_f)
    print(
        f"  Modes with fc in [{low_f}, {high_f}] GHz ({len(range_modes)}): "
        + (
            ", ".join(f"{m.label} ({m.fc_ghz:.2f} GHz)" for m in range_modes)
            if range_modes
            else "None"
        )
    )
    return case


def main() -> None:
    cases: List[WaveguideCase] = []
    case_no = 1
    while True:
        case = build_configuration(case_no)
        if case:
            cases.append(case)
        again = input("\nDo you want to test another configuration? (y/n): ").strip().lower()
        if again not in ("y", "yes"):
            break
        case_no += 1

    print_comparison_table(cases)
    if len(cases) >= 2:
        plot_direct_comparison_suite(cases[0], cases[1])
    else:
        print("\n[Info] Enter at least 2 configurations to generate direct comparison plots.")
    run_sorting_benchmark()


if __name__ == "__main__":
    main()

