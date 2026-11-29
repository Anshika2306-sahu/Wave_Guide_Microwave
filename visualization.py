"""Comparison plots (dispersion, E/H fields, S-parameters) and sorting benchmark plots."""

import math
import random
import time
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from mode_algorithms import bubble_sort_modes, merge_sort_modes
from waveguide_physics import C_LIGHT, ETA_0, ModeRecord, WaveguideCase


def plot_direct_comparison_suite(c1: WaveguideCase, c2: WaveguideCase) -> None:
    """Generate comparison plots with full parameters (a, b, eps_r, f_op, L, bounds) in headings & labels."""
    hdr_c1 = (
        f"Config #1: a={c1.a_mm} mm, b={c1.b_mm} mm, εr={c1.eps_r}, "
        f"f_op={c1.f_ghz} GHz, L={c1.length_mm} mm, max=({c1.m_max},{c1.n_max})"
    )
    hdr_c2 = (
        f"Config #2: a={c2.a_mm} mm, b={c2.b_mm} mm, εr={c2.eps_r}, "
        f"f_op={c2.f_ghz} GHz, L={c2.length_mm} mm, max=({c2.m_max},{c2.n_max})"
    )

    # --- Figure 1: Cutoff Frequency, Dispersion (f vs beta), Velocity & Impedance Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))
    fig.suptitle(
        f"Waveguide Comparison — {hdr_c1}\nvs. {hdr_c2}",
        fontsize=11,
        fontweight="bold",
    )

    ax1 = axes[0, 0]
    map1 = {m.label: m.fc_ghz for m in c1.sorted_modes}
    map2 = {m.label: m.fc_ghz for m in c2.sorted_modes}
    all_labels = list(
        dict.fromkeys([m.label for m in c1.sorted_modes] + [m.label for m in c2.sorted_modes])
    )
    x_idx = np.arange(len(all_labels))
    width = 0.38
    fc1_vals = [map1.get(lbl, np.nan) for lbl in all_labels]
    fc2_vals = [map2.get(lbl, np.nan) for lbl in all_labels]

    ax1.bar(
        x_idx - width / 2,
        fc1_vals,
        width,
        label=f"C1 (a={c1.a_mm}, b={c1.b_mm}, εr={c1.eps_r}, fc10={c1.sorted_modes[0].fc_ghz:.2f} GHz)",
        color="#1565c0",
    )
    ax1.bar(
        x_idx + width / 2,
        fc2_vals,
        width,
        label=f"C2 (a={c2.a_mm}, b={c2.b_mm}, εr={c2.eps_r}, fc10={c2.sorted_modes[0].fc_ghz:.2f} GHz)",
        color="#ef6c00",
    )
    ax1.axhline(c1.f_ghz, color="#1565c0", linestyle="--", linewidth=1.1, label=f"C1 f_op={c1.f_ghz} GHz")
    ax1.axhline(c2.f_ghz, color="#ef6c00", linestyle=":", linewidth=1.3, label=f"C2 f_op={c2.f_ghz} GHz")
    ax1.set_title(
        f"Cutoff Frequency Comparison [a1={c1.a_mm},b1={c1.b_mm},εr1={c1.eps_r} vs a2={c2.a_mm},b2={c2.b_mm},εr2={c2.eps_r}]",
        fontsize=9.5,
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(all_labels, rotation=45)
    ax1.set_ylabel("Cutoff Frequency fc (GHz)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=7.2)

    ax2 = axes[0, 1]
    max_fc_all = max(
        max(m.fc_ghz for m in c1.sorted_modes), max(m.fc_ghz for m in c2.sorted_modes)
    )
    f_plot_max = max(c1.f_ghz, c2.f_ghz, max_fc_all) * 1.35

    for case, col in [(c1, "#1565c0"), (c2, "#ef6c00")]:
        v_med = C_LIGHT / math.sqrt(case.eps_r)
        for m_idx, style in [(0, "-"), (1, "--")]:
            if m_idx < len(case.sorted_modes):
                m = case.sorted_modes[m_idx]
                if m.fc_ghz < f_plot_max:
                    freqs = np.linspace(m.fc_ghz, f_plot_max, 250)
                    k_m = 2.0 * np.pi * (freqs * 1e9) / v_med
                    beta = k_m * np.sqrt(np.maximum(0.0, 1.0 - (m.fc_ghz / freqs) ** 2))
                    ax2.plot(
                        beta,
                        freqs,
                        color=col,
                        linestyle=style,
                        linewidth=1.8,
                        label=f"C{case.case_no} ({case.a_mm}x{case.b_mm}, εr={case.eps_r}) {m.label} fc={m.fc_ghz:.2f}G",
                    )
    ax2.set_title(
        f"Dispersion (f vs β) [C1: {c1.a_mm}x{c1.b_mm}mm, εr={c1.eps_r} | C2: {c2.a_mm}x{c2.b_mm}mm, εr={c2.eps_r}]",
        fontsize=9.5,
    )
    ax2.set_xlabel("Phase Constant β (rad/m)")
    ax2.set_ylabel("Frequency f (GHz)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.0)

    ax3 = axes[1, 0]
    for case, col in [(c1, "#1565c0"), (c2, "#ef6c00")]:
        dom = case.sorted_modes[0]
        v_med = C_LIGHT / math.sqrt(case.eps_r)
        freqs = np.linspace(dom.fc_ghz * 1.02, f_plot_max, 250)
        factor = np.sqrt(1.0 - (dom.fc_ghz / freqs) ** 2)
        ax3.plot(
            freqs,
            (v_med / C_LIGHT) / factor,
            color=col,
            linestyle="-",
            linewidth=1.8,
            label=f"C{case.case_no} (a={case.a_mm},b={case.b_mm},εr={case.eps_r}) {dom.label} vp/c",
        )
        ax3.plot(
            freqs,
            (v_med / C_LIGHT) * factor,
            color=col,
            linestyle="--",
            linewidth=1.8,
            label=f"C{case.case_no} (a={case.a_mm},b={case.b_mm},εr={case.eps_r}) {dom.label} vg/c",
        )
    ax3.set_ylim(0, 3.0)
    ax3.set_title(
        f"Dominant Velocity Dispersion [f_op1={c1.f_ghz}GHz, εr1={c1.eps_r} vs f_op2={c2.f_ghz}GHz, εr2={c2.eps_r}]",
        fontsize=9.5,
    )
    ax3.set_xlabel("Frequency (GHz)")
    ax3.set_ylabel("Normalized Velocity (v / c)")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.0, ncol=2)

    ax4 = axes[1, 1]
    for case, col in [(c1, "#1565c0"), (c2, "#ef6c00")]:
        dom = case.sorted_modes[0]
        eta_med = ETA_0 / math.sqrt(case.eps_r)
        freqs = np.linspace(dom.fc_ghz * 1.02, f_plot_max, 250)
        factor = np.sqrt(1.0 - (dom.fc_ghz / freqs) ** 2)
        z_curve = (eta_med / factor) if dom.mode_type == "TE" else (eta_med * factor)
        ax4.plot(
            freqs,
            z_curve,
            color=col,
            linewidth=1.8,
            label=f"C{case.case_no} (a={case.a_mm},b={case.b_mm},εr={case.eps_r}) {dom.label} Z_{dom.mode_type}",
        )
    ax4.set_ylim(0, 1200)
    ax4.set_title(
        f"Dominant Wave Impedance [C1: {c1.a_mm}x{c1.b_mm}, εr={c1.eps_r} | C2: {c2.a_mm}x{c2.b_mm}, εr={c2.eps_r}]",
        fontsize=9.5,
    )
    ax4.set_xlabel("Frequency (GHz)")
    ax4.set_ylabel("Wave Impedance (Ω)")
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(fontsize=7.5)

    top5_c1 = ", ".join(m.label for m in c1.sorted_modes[:5])
    top5_c2 = ", ".join(m.label for m in c2.sorted_modes[:5])
    fig.text(
        0.5,
        0.01,
        f"C1 ({c1.a_mm}x{c1.b_mm}mm, εr={c1.eps_r}, f={c1.f_ghz}GHz) Dom: {c1.sorted_modes[0].label} | Top 5: [{top5_c1}]   ||   "
        f"C2 ({c2.a_mm}x{c2.b_mm}mm, εr={c2.eps_r}, f={c2.f_ghz}GHz) Dom: {c2.sorted_modes[0].label} | Top 5: [{top5_c2}]",
        ha="center",
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    plt.savefig("comparison_dispersion_and_modes.png", dpi=200)
    print("  [Plot Saved] 'comparison_dispersion_and_modes.png'")
    plt.show()

    # --- Figure 2: Dominant Mode E & H Field + Vector Arrows Comparison ---
    fig_eh, axes_eh = plt.subplots(2, 2, figsize=(14, 10))
    fig_eh.suptitle(
        f"Transverse |E_t| & |H_t| Field + Vector Arrows Comparison\n{hdr_c1}  ||  {hdr_c2}",
        fontsize=10.5,
        fontweight="bold",
    )
    for row_idx, case in enumerate([c1, c2]):
        dom = case.sorted_modes[0]
        x = np.linspace(0.0, case.a_mm, 64)
        y = np.linspace(0.0, case.b_mm, 48)
        X, Y = np.meshgrid(x, y)
        kx = dom.m * np.pi / case.a_mm
        ky = dom.n * np.pi / case.b_mm

        if dom.mode_type == "TE":
            Ex = ky * np.cos(kx * X) * np.sin(ky * Y)
            Ey = -kx * np.sin(kx * X) * np.cos(ky * Y)
            Hx = kx * np.sin(kx * X) * np.cos(ky * Y)
            Hy = ky * np.cos(kx * X) * np.sin(ky * Y)
        else:
            Ex = -kx * np.cos(kx * X) * np.sin(ky * Y)
            Ey = -ky * np.sin(kx * X) * np.cos(ky * Y)
            Hx = ky * np.sin(kx * X) * np.cos(ky * Y)
            Hy = -kx * np.cos(kx * X) * np.sin(ky * Y)

        E_mag = np.hypot(Ex, Ey)
        H_mag = np.hypot(Hx, Hy)

        step_x = max(1, len(x) // 16)
        step_y = max(1, len(y) // 12)
        Xs = X[::step_y, ::step_x]
        Ys = Y[::step_y, ::step_x]

        im_e = axes_eh[row_idx, 0].pcolormesh(X, Y, E_mag, shading="auto", cmap="inferno")
        axes_eh[row_idx, 0].quiver(
            Xs,
            Ys,
            Ex[::step_y, ::step_x],
            Ey[::step_y, ::step_x],
            color="cyan",
            angles="xy",
            scale_units="xy",
            scale=None,
            width=0.0035,
            headwidth=3.5,
        )
        axes_eh[row_idx, 0].set_title(
            f"C{case.case_no} ({dom.label}): a={case.a_mm}mm, b={case.b_mm}mm, εr={case.eps_r}, f={case.f_ghz}GHz — E_t",
            fontsize=9.5,
        )
        axes_eh[row_idx, 0].set_xlabel("x (mm)")
        axes_eh[row_idx, 0].set_ylabel("y (mm)")
        fig_eh.colorbar(im_e, ax=axes_eh[row_idx, 0])

        im_h = axes_eh[row_idx, 1].pcolormesh(X, Y, H_mag, shading="auto", cmap="viridis")
        axes_eh[row_idx, 1].quiver(
            Xs,
            Ys,
            Hx[::step_y, ::step_x],
            Hy[::step_y, ::step_x],
            color="white",
            angles="xy",
            scale_units="xy",
            scale=None,
            width=0.0035,
            headwidth=3.5,
        )
        axes_eh[row_idx, 1].set_title(
            f"C{case.case_no} ({dom.label}): a={case.a_mm}mm, b={case.b_mm}mm, εr={case.eps_r}, f={case.f_ghz}GHz — H_t",
            fontsize=9.5,
        )
        axes_eh[row_idx, 1].set_xlabel("x (mm)")
        axes_eh[row_idx, 1].set_ylabel("y (mm)")
        fig_eh.colorbar(im_h, ax=axes_eh[row_idx, 1])

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("comparison_eh_fields.png", dpi=200)
    print("  [Plot Saved] 'comparison_eh_fields.png'")
    plt.show()

    # --- Figure 3: S-Parameter (|S21| dB & |S11|) Comparison Across Modes ---
    fig_s, (ax_s21, ax_s11) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig_s.suptitle(
        f"Two-Port S-Parameter Comparison\n{hdr_c1}  ||  {hdr_c2}",
        fontsize=10.5,
        fontweight="bold",
    )
    s21_1 = [max(m.s21_db, -120.0) for m in c1.sorted_modes]
    s21_2 = [max(m.s21_db, -120.0) for m in c2.sorted_modes]
    s11_1 = [m.s11_mag for m in c1.sorted_modes]
    s11_2 = [m.s11_mag for m in c2.sorted_modes]

    ax_s21.bar(
        x_idx - width / 2,
        [s21_1[i] if i < len(s21_1) else np.nan for i in range(len(all_labels))],
        width,
        label=f"C1 (a={c1.a_mm},b={c1.b_mm},εr={c1.eps_r},f={c1.f_ghz}G,L={c1.length_mm}mm)",
        color="#1565c0",
    )
    ax_s21.bar(
        x_idx + width / 2,
        [s21_2[i] if i < len(s21_2) else np.nan for i in range(len(all_labels))],
        width,
        label=f"C2 (a={c2.a_mm},b={c2.b_mm},εr={c2.eps_r},f={c2.f_ghz}G,L={c2.length_mm}mm)",
        color="#ef6c00",
    )
    ax_s21.set_xticks(x_idx)
    ax_s21.set_xticklabels(all_labels, rotation=45)
    ax_s21.set_ylabel("|S21| (dB, clipped at -120 dB)")
    ax_s21.set_title(
        f"Transmission |S21| (dB) [L1={c1.length_mm}mm, εr1={c1.eps_r} vs L2={c2.length_mm}mm, εr2={c2.eps_r}]",
        fontsize=9.5,
    )
    ax_s21.grid(axis="y", linestyle=":", alpha=0.6)
    ax_s21.legend(fontsize=7.5)

    ax_s11.bar(
        x_idx - width / 2,
        [s11_1[i] if i < len(s11_1) else np.nan for i in range(len(all_labels))],
        width,
        label=f"C1 (a={c1.a_mm},b={c1.b_mm},εr={c1.eps_r},f={c1.f_ghz}G,L={c1.length_mm}mm)",
        color="#2e7d32",
    )
    ax_s11.bar(
        x_idx + width / 2,
        [s11_2[i] if i < len(s11_2) else np.nan for i in range(len(all_labels))],
        width,
        label=f"C2 (a={c2.a_mm},b={c2.b_mm},εr={c2.eps_r},f={c2.f_ghz}G,L={c2.length_mm}mm)",
        color="#c62828",
    )
    ax_s11.set_xticks(x_idx)
    ax_s11.set_xticklabels(all_labels, rotation=45)
    ax_s11.set_ylabel("|S11| Magnitude")
    ax_s11.set_title(
        f"Reflection |S11| [L1={c1.length_mm}mm, εr1={c1.eps_r} vs L2={c2.length_mm}mm, εr2={c2.eps_r}]",
        fontsize=9.5,
    )
    ax_s11.grid(axis="y", linestyle=":", alpha=0.6)
    ax_s11.legend(fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig("comparison_s_parameters.png", dpi=200)
    print("  [Plot Saved] 'comparison_s_parameters.png'")
    plt.show()


def run_sorting_benchmark() -> None:
    """Benchmark Merge Sort O(N log N) vs Bubble Sort O(N^2) and save plot."""
    sizes = [50, 200, 500, 1000, 2000]
    merge_ms: List[float] = []
    bubble_ms: List[float] = []

    print("\n" + "=" * 78)
    print("SORTING ALGORITHM BENCHMARK: Merge Sort O(N log N) vs. Bubble Sort O(N^2)")
    print("-" * 78)
    print(f"{'Mode Count (N)':<16} {'Merge Sort (ms)':<20} {'Bubble Sort (ms)':<20} {'Speedup':<12}")
    print("-" * 78)

    for sz in sizes:
        sample = [
            ModeRecord("TE", i, i + 1, random.uniform(5.0, 500.0)) for i in range(sz)
        ]

        t0 = time.perf_counter()
        for _ in range(5):
            merge_sort_modes(sample)
        m_time = (time.perf_counter() - t0) / 5.0 * 1000.0
        merge_ms.append(m_time)

        t0 = time.perf_counter()
        for _ in range(5):
            bubble_sort_modes(sample)
        b_time = (time.perf_counter() - t0) / 5.0 * 1000.0
        bubble_ms.append(b_time)

        print(f"{sz:<16} {m_time:<20.4f} {b_time:<20.4f} {b_time / m_time:<10.1f}x")
    print("=" * 78)

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(sizes, merge_ms, marker="o", linewidth=2, color="#1565c0", label="Merge Sort — O(N log N)")
    plt.plot(sizes, bubble_ms, marker="s", linewidth=2, color="#c62828", label="Bubble Sort — O(N²)")
    plt.title(
        "Sorting Execution Time vs. Mode Count N (5-Run Avg, Random fc in [5, 500] GHz)",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.xlabel("Number of Generated Modes (N)")
    plt.ylabel("Execution Time (ms)")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("sorting_benchmark.png", dpi=200)
    print("  [Plot Saved] 'sorting_benchmark.png'")
    plt.show()

