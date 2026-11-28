"""Waveguide constants, data models, mode generation, and propagation/S-parameter physics."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple

C_LIGHT: float = 2.99792458e8  # Speed of light in vacuum (m/s)
ETA_0: float = 120.0 * math.pi  # Intrinsic wave impedance of free space (Ohms)


@dataclass
class ModeRecord:
    """Stores mode identity, cutoff frequency, propagation & S-parameter data."""

    mode_type: str  # "TE" or "TM"
    m: int
    n: int
    fc_ghz: float
    status: str = "Evanescent"
    beta_rad_m: Optional[float] = None
    alpha_np_m: Optional[float] = None
    v_phase_m_s: Optional[float] = None
    v_group_m_s: Optional[float] = None
    z_te_ohm: Optional[float] = None
    z_tm_ohm: Optional[float] = None
    s11_mag: float = 1.0
    s21_mag: float = 0.0
    s21_db: float = -999.0
    s21_deg: float = 0.0

    @property
    def label(self) -> str:
        """Consistent mode label such as TE10, TE20, TE01, TM11."""
        return f"{self.mode_type}{self.m}{self.n}"


@dataclass
class WaveguideCase:
    """Holds inputs, sorted modes, and summary metrics for one waveguide configuration."""

    case_no: int
    a_mm: float
    b_mm: float
    eps_r: float
    f_ghz: float
    length_mm: float
    m_max: int
    n_max: int
    raw_modes: List[ModeRecord]
    sorted_modes: List[ModeRecord]
    summary: Dict[str, str]

    @property
    def tag(self) -> str:
        """Concise parameter tag including a, b, eps_r, and f_op."""
        return (
            f"C{self.case_no} (a={self.a_mm}mm, b={self.b_mm}mm, "
            f"εr={self.eps_r}, f={self.f_ghz}GHz)"
        )


def generate_modes(
    a_mm: float, b_mm: float, m_max: int, n_max: int, eps_r: float
) -> List[ModeRecord]:
    """Generate unique valid TE and TM mode records in dielectric of permittivity eps_r."""
    a_m = a_mm * 1e-3
    b_m = b_mm * 1e-3
    v_med = C_LIGHT / math.sqrt(eps_r)
    records: List[ModeRecord] = []
    seen: Set[Tuple[str, int, int]] = set()

    for m in range(m_max + 1):
        for n in range(n_max + 1):
            if (m + n) >= 1:
                te_key = ("TE", m, n)
                if te_key not in seen:
                    seen.add(te_key)
                    fc_hz = (v_med / 2.0) * math.sqrt(
                        (m / a_m) ** 2 + (n / b_m) ** 2
                    )
                    records.append(ModeRecord("TE", m, n, fc_hz / 1e9))

            if m >= 1 and n >= 1:
                tm_key = ("TM", m, n)
                if tm_key not in seen:
                    seen.add(tm_key)
                    fc_hz = (v_med / 2.0) * math.sqrt(
                        (m / a_m) ** 2 + (n / b_m) ** 2
                    )
                    records.append(ModeRecord("TM", m, n, fc_hz / 1e9))

    return records


def compute_propagation_and_s_params(
    sorted_modes: List[ModeRecord], f_ghz: float, eps_r: float, length_mm: float
) -> None:
    """Compute propagation constants, impedances, and 2-port section S-parameters."""
    f_hz = f_ghz * 1e9
    v_med = C_LIGHT / math.sqrt(eps_r)
    eta_med = ETA_0 / math.sqrt(eps_r)
    k_med = 2.0 * math.pi * f_hz / v_med
    length_m = length_mm * 1e-3

    for mode in sorted_modes:
        fc_hz = mode.fc_ghz * 1e9
        if f_hz > fc_hz:
            mode.status = "Propagating"
            factor = math.sqrt(1.0 - (fc_hz / f_hz) ** 2)
            beta = k_med * factor
            mode.beta_rad_m = beta
            mode.alpha_np_m = 0.0
            mode.v_phase_m_s = v_med / factor
            mode.v_group_m_s = v_med * factor
            mode.z_te_ohm = eta_med / factor
            mode.z_tm_ohm = eta_med * factor

            phase_rad = -beta * length_m
            s21_complex = complex(math.cos(phase_rad), math.sin(phase_rad))
            mode.s11_mag = 0.0
            mode.s21_mag = abs(s21_complex)
            mode.s21_db = 0.0
            mode.s21_deg = math.degrees(math.atan2(s21_complex.imag, s21_complex.real))
        else:
            mode.status = "Evanescent"
            att_factor = math.sqrt(max(0.0, (fc_hz / f_hz) ** 2 - 1.0))
            alpha = k_med * att_factor
            mode.alpha_np_m = alpha
            atten_len = math.exp(-alpha * length_m)
            mode.s11_mag = math.sqrt(max(0.0, 1.0 - atten_len ** 2))
            mode.s21_mag = atten_len
            mode.s21_db = (
                20.0 * math.log10(atten_len) if atten_len > 1e-12 else -240.0
            )
            mode.s21_deg = -90.0

