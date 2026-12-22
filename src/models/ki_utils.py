"""Thermodynamic Ki equilibrium conversions and display formatting for human adenosine receptors."""
import math


def pchembl_to_ki_nm(pchembl: float) -> float:
    """Convert logarithmic pChEMBL (-log10 M) monotonically to nanomolar equilibrium constant Ki (nM)."""
    val = float(pchembl)
    if not math.isfinite(val) or val < 0.0:
        return float("inf")
    molar = 10.0 ** (-val)
    return molar * 1e9


def format_ki_display(ki_nm: float) -> str:
    """Format Ki cleanly in pM, nM, or uM."""
    val = float(ki_nm)
    if not math.isfinite(val) or val >= 100000.0:
        return "> 100 uM (Inactive)"
    if val < 1.0:
        return f"{val * 1000:.1f} pM"
    if val < 1000.0:
        return f"{val:.2f} nM"
    return f"{val / 1000.0:.2f} uM"
