"""Deterministic SMARTS-based target liability and PDE off-target heuristic screen."""
from typing import Any, Dict

from rdkit import Chem

from src.chem_utils import canonicalize

_XANTHINE_CORE = Chem.MolFromSmarts("O=c1[#7;r6]c(=O)c2[#7;r5]c[#7;r5]c2[#7;r6]1")
_PURINE_LIKE = Chem.MolFromSmarts("n1cnc2[#7;r5]c[#7;r5]c2c1")


def evaluate_safety_profile(
    predictions: Dict[str, float],
    smiles: str,
    in_domain: bool = True,
    efficacy_class: str = "Unclassified",
) -> Dict[str, Any]:
    """Screen heuristic A1/A3 affinity alerts (gated on efficacy motif) and deterministic PDE structural motifs."""
    canon = canonicalize(smiles) if isinstance(smiles, str) else None
    mol = Chem.MolFromSmiles(canon) if canon else None
    has_xanthine = bool(mol and mol.HasSubstructMatch(_XANTHINE_CORE))
    has_purine_like = bool(mol and mol.HasSubstructMatch(_PURINE_LIKE))

    # Deterministic SMARTS PDE alert runs regardless of applicability domain
    if has_xanthine:
        pde_risk = "HIGH (Xanthine Core Motif - Screen PDE1-10 Off-Targets; activity unassayed)"
    elif has_purine_like:
        pde_risk = "MODERATE (Purine-like Motif - Optional PDE Counter-Screen; activity unassayed)"
    else:
        pde_risk = "LOW (No Xanthine Motif Detected - PDE Activity Unassayed)"

    caveat = "Binding pKi alone does not prove functional agonism or clinical toxicity."

    if not in_domain:
        return {
            "a1_bradycardia_risk": "Unknown (Out of Applicability Domain - Do Not Treat as Low Risk)",
            "a3_mast_cell_risk": "Unknown (Out of Applicability Domain - Do Not Treat as Low Risk)",
            "pde_cross_reactivity": pde_risk,
            "overall_safety_index": "Unknown (Out of Domain)",
            "is_heuristic": True,
            "binding_pki_caveat": caveat,
        }

    p_a1 = float(predictions.get("A1", 0.0) or 0.0)
    p_a3 = float(predictions.get("A3", 0.0) or 0.0)
    eff = str(efficacy_class or "Unclassified").strip()

    if eff == "Antagonist":
        a1_risk = "LOW (Antagonist Motif: A1 blockade causes diuresis/tachycardia, not agonist AV-block)"
        a3_risk = "LOW (Antagonist Motif: rodent A3 mast-cell degranulation is agonist-mediated)"
    else:
        qualifier = "Agonist Motif" if eff == "Agonist" else "Direction Unverified - Verify Agonism"
        if p_a1 >= 7.5:
            a1_risk = f"HIGH (Nanomolar A1 Affinity <= 32 nM; {qualifier} AV-Block Alert)"
        elif p_a1 >= 6.0:
            a1_risk = f"MODERATE (Sub-micromolar A1 Affinity, 32 nM - 1 uM; {qualifier} Bradycardia Alert)"
        else:
            a1_risk = "LOW (A1 pKi < 6.0 - Low Off-Target A1 Affinity)"

        if p_a3 >= 7.5:
            a3_risk = f"HIGH (Nanomolar A3 Affinity <= 32 nM; {qualifier} Rodent Mast-Cell Alert)"
        elif p_a3 >= 6.0:
            a3_risk = f"MODERATE (Sub-micromolar A3 Affinity, 32 nM - 1 uM; {qualifier} Rodent Mast-Cell Alert)"
        else:
            a3_risk = "LOW (A3 pKi < 6.0 - Low Off-Target A3 Affinity)"

    risk_count = sum(1 for r in (a1_risk, a3_risk, pde_risk) if r.startswith("HIGH"))
    if risk_count == 0:
        safety_idx = "HEURISTIC_NO_HIGH_ALERTS (Assay Verification Required)"
    elif risk_count == 1:
        safety_idx = "HEURISTIC_MONITORED (1 High Alert Identified)"
    else:
        safety_idx = "HEURISTIC_ELEVATED (Multiple Off-Target / Cardiac Alerts)"

    return {
        "a1_bradycardia_risk": a1_risk,
        "a3_mast_cell_risk": a3_risk,
        "pde_cross_reactivity": pde_risk,
        "overall_safety_index": safety_idx,
        "is_heuristic": True,
        "binding_pki_caveat": caveat,
    }
