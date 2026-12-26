"""Pfizer CNS-MPO-like heuristic (Wager et al., 2010/2016) and Clark LogBB screen (not experimental ADMET)."""
import math
from typing import Any, Dict

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

from src.chem_utils import canonicalize

_GUANIDINE_AMIDINE = Chem.MolFromSmarts("[NX3,NX2]=[CX3]([NX3])[NX3]")
_MORPHOLINE = Chem.MolFromSmarts("C1COCCN1")
_ALIPHATIC_BASIC_AMINE = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(n);!$(N=C);!$(NC#N);!$(Nc)]")
_RING_AMINE = Chem.MolFromSmarts("[NX3;R;!$(NC=O);!$(NS=O);!$(n);!$(Nc)]")
_PYRIDINE_LIKE = Chem.MolFromSmarts("n1ccccc1")
_ANILINE_LIKE = Chem.MolFromSmarts("c[NH2,NH1X3;!$(NC=O);!$(NS=O)]")
_CARBOXYL = Chem.MolFromSmarts("C(=O)[OH]")
_TETRAZOLE = Chem.MolFromSmarts("c1nnn[nH]1")


def _mpo_monotonic(val: float, low: float, high: float, increasing: bool = False) -> float:
    """Linear desirability ramp between bounds."""
    if increasing:
        if val <= low:
            return 0.0
        if val >= high:
            return 1.0
        return (val - low) / (high - low)
    if val <= low:
        return 1.0
    if val >= high:
        return 0.0
    return (high - val) / (high - low)


def _mpo_tpsa_wager2010(tpsa: float) -> float:
    """Wager et al. (2010) TPSA hump: 1.0 on [40, 90], linear taper to 0.0 at 20 and 120."""
    if tpsa <= 20.0 or tpsa >= 120.0:
        return 0.0
    if tpsa < 40.0:
        return (tpsa - 20.0) / 20.0
    if tpsa <= 90.0:
        return 1.0
    return (120.0 - tpsa) / 30.0


def evaluate_cns_admet(smiles: str) -> Dict[str, Any]:
    """Compute Pfizer-style 6-parameter CNS-MPO-like heuristic (0-6), Henderson-Hasselbalch LogD7.4, and Clark LogBB."""
    canon = canonicalize(smiles) if isinstance(smiles, str) else None
    mol = Chem.MolFromSmiles(canon) if canon else None
    if mol is None:
        return {
            "cns_mpo_score": 0.0,
            "cns_class": "Invalid Structure",
            "log_bb": 0.0,
            "bbb_status": "Unknown",
            "mpo_components": {},
            "is_heuristic": True,
            "method_note": "Empirical RDKit/SMARTS Henderson-Hasselbalch CNS-MPO-like heuristic (not a calibrated experimental ADMET predictor)",
        }

    c_logp = float(Descriptors.MolLogP(mol))
    mw = float(Descriptors.MolWt(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))

    # Independent basic and acidic center assignment (handles zwitterions properly)
    has_basic = True
    if mol.HasSubstructMatch(_GUANIDINE_AMIDINE):
        est_pka_base = 12.0
    elif mol.HasSubstructMatch(_MORPHOLINE):
        est_pka_base = 7.4
    elif mol.HasSubstructMatch(_ALIPHATIC_BASIC_AMINE) or mol.HasSubstructMatch(_RING_AMINE):
        est_pka_base = 9.2
    elif mol.HasSubstructMatch(_PYRIDINE_LIKE):
        est_pka_base = 5.2
    elif mol.HasSubstructMatch(_ANILINE_LIKE):
        est_pka_base = 4.6
    else:
        est_pka_base = 2.0
        has_basic = False

    has_acid = False
    est_pka_acid = 14.0
    if mol.HasSubstructMatch(_CARBOXYL):
        has_acid = True
        est_pka_acid = 4.5
    elif mol.HasSubstructMatch(_TETRAZOLE):
        has_acid = True
        est_pka_acid = 4.9

    # Henderson-Hasselbalch ionization at pH 7.4 combining independent base + acid terms
    ion_ratio = 0.0
    if has_basic:
        ion_ratio += 10.0 ** (est_pka_base - 7.4)
    if has_acid:
        ion_ratio += 10.0 ** (7.4 - est_pka_acid)
    c_logd = round(c_logp - math.log10(1.0 + ion_ratio), 2)

    score_logp = _mpo_monotonic(c_logp, 3.0, 5.0)
    score_logd = _mpo_monotonic(c_logd, 2.0, 4.0)
    score_mw = _mpo_monotonic(mw, 360.0, 500.0)
    score_tpsa = _mpo_tpsa_wager2010(tpsa)
    score_hbd = _mpo_monotonic(float(hbd), 0.5, 3.5)
    score_pka = _mpo_monotonic(est_pka_base, 8.0, 10.0)

    cns_mpo = score_logp + score_logd + score_mw + score_tpsa + score_hbd + score_pka

    log_bb = (0.152 * c_logp) - (0.0148 * tpsa) + 0.139
    bbb_permeable = log_bb > -0.3 and tpsa < 90.0

    if log_bb > -0.3 and tpsa < 90.0:
        bbb_status = "High CNS Permeability (LogBB > -0.3, TPSA < 90 A^2)"
    elif log_bb > -0.3 and tpsa >= 90.0:
        bbb_status = "High-TPSA Polar Penalty (LogBB > -0.3 but TPSA >= 90 A^2)"
    elif log_bb > -0.75:
        bbb_status = "Moderate BBB Partitioning (-0.75 < LogBB <= -0.3)"
    elif log_bb >= -1.0:
        bbb_status = "Borderline BBB Partitioning (Near -1.0 Cutoff)"
    else:
        bbb_status = "Low BBB Partitioning (LogBB < -1.0)"

    if cns_mpo >= 4.0 and bbb_permeable:
        cns_class = "CNS-Penetrant Heuristic (High BBB Permeability Profile)"
    elif cns_mpo >= 3.0:
        cns_class = "Moderate CNS Distribution Heuristic"
    else:
        cns_class = "Peripherally-Restricted Heuristic (Low CNS Penetration Profile)"

    return {
        "cns_mpo_score": round(cns_mpo, 2),
        "cns_class": cns_class,
        "log_bb": round(log_bb, 2),
        "bbb_status": bbb_status,
        "est_pka": round(est_pka_base, 1) if has_basic else None,
        "est_pka_acid": round(est_pka_acid, 1) if has_acid else None,
        "est_pka_display": f"{est_pka_base:.1f}" if has_basic else "None (Acidic/Neutral)",
        "c_logd74": round(c_logd, 2),
        "is_heuristic": True,
        "method_note": "Empirical RDKit/SMARTS Henderson-Hasselbalch CNS-MPO-like heuristic (not a calibrated experimental ADMET predictor)",
        "mpo_components": {
            "CLogP Score": round(score_logp, 2),
            "CLogD Score": round(score_logd, 2),
            "MW Score": round(score_mw, 2),
            "TPSA Score": round(score_tpsa, 2),
            "HBD Score": round(score_hbd, 2),
            "pKa Score": round(score_pka, 2),
        },
    }
