"""Sorting, degeneracy detection, and search/filtering algorithms for waveguide modes."""

from typing import List, Optional, Tuple

from waveguide_physics import ModeRecord


def merge_sort_modes(modes: List[ModeRecord]) -> List[ModeRecord]:
    """Sort ModeRecord list ascending by cutoff frequency — O(N log N)."""
    if len(modes) <= 1:
        return list(modes)

    mid = len(modes) // 2
    left = merge_sort_modes(modes[:mid])
    right = merge_sort_modes(modes[mid:])

    merged: List[ModeRecord] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i].fc_ghz <= right[j].fc_ghz:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def bubble_sort_modes(modes: List[ModeRecord]) -> List[ModeRecord]:
    """Baseline O(N^2) Bubble Sort used solely for empirical runtime comparison."""
    arr = list(modes)
    n = len(arr)
    for i in range(n):
        swapped = False
        for j in range(0, n - i - 1):
            if arr[j].fc_ghz > arr[j + 1].fc_ghz:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped = True
        if not swapped:
            break
    return arr


def find_degenerate_modes(
    sorted_modes: List[ModeRecord], tol_ghz: float = 1e-6
) -> List[Tuple[ModeRecord, ModeRecord, float]]:
    """Identify adjacent mode pairs with identical or nearly identical fc."""
    matches: List[Tuple[ModeRecord, ModeRecord, float]] = []
    for idx in range(len(sorted_modes) - 1):
        m1, m2 = sorted_modes[idx], sorted_modes[idx + 1]
        diff = abs(m2.fc_ghz - m1.fc_ghz)
        if diff <= tol_ghz:
            matches.append((m1, m2, diff))
    return matches


def search_by_label(modes: List[ModeRecord], target_label: str) -> Optional[ModeRecord]:
    """Search for a mode by label (e.g., 'TE10' or 'TM11')."""
    normalized = target_label.strip().upper()
    for mode in modes:
        if mode.label.upper() == normalized:
            return mode
    return None


def filter_below_frequency(modes: List[ModeRecord], freq_ghz: float) -> List[ModeRecord]:
    """Return modes with cutoff frequency strictly below freq_ghz."""
    return [m for m in modes if m.fc_ghz < freq_ghz]


def filter_in_range(
    modes: List[ModeRecord], low_ghz: float, high_ghz: float
) -> List[ModeRecord]:
    """Return modes with cutoff frequency within [low_ghz, high_ghz]."""
    return [m for m in modes if low_ghz <= m.fc_ghz <= high_ghz]

