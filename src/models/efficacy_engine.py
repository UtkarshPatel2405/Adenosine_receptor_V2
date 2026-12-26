"""Deterministic 2D SMARTS pharmacophore motif heuristics (NOT a calibrated ML probability)."""
from typing import Any, Dict

from rdkit import Chem

from src.chem_utils import canonicalize

_RIBOSE_SMARTS = Chem.MolFromSmarts("C1OC(CO)C(O)C1O")
_CARBOXAMIDE_RIBOSE = Chem.MolFromSmarts("C1OC(C(=O)N)C(O)C1O")
_AMINOPYRIDINE_DICARBONITRILE = Chem.MolFromSmarts("N#Cc1c(N)nc(*)c(C#N)c1")
_XANTHINE_CORE = Chem.MolFromSmarts("O=c1[#7;r6]c(=O)c2[#7;r5]c[#7;r5]c2[#7;r6]1")
_TRIAZOLOTRIAZINE = Chem.MolFromSmarts("c1nc2ncnn2cn1")
_TRIAZOLOPYRIMIDINE = Chem.MolFromSmarts("c1cc2ncnn2cn1")
_QUINAZOLINE_UREA = Chem.MolFromSmarts("c1ccc2ncnc(NC(=O)N)c2c1")


def predict_functional_efficacy(
    smiles: str,
    primary_subtype: str,
    max_pchembl: float,
    in_domain: bool = True,
    threshold: float = 6.0,
) -> Dict[str, Any]:
    """Assign qualitative 2D SMARTS MoA motif hypotheses (heuristic only, never a calibrated probability)."""
    cutoff = float(threshold)
    if not in_domain:
        return {
            "mode_of_action": "Unclassified (Out of Domain; Heuristic)",
            "efficacy_class": "Unclassified (Out of Domain)",
            "motif_heuristic_tier": "out_of_domain",
            "is_calibrated_probability": False,
            "is_heuristic": True,
            "signaling_pathway": "Unknown (Out of Domain)",
            "therapeutic_indication": "None (Out of Domain; experimental assay required)",
        }
    if max_pchembl < cutoff or primary_subtype not in ("A1", "A2A", "A2B", "A3"):
        return {
            "mode_of_action": "Predicted Below Potency Threshold (Heuristic)",
            "efficacy_class": "Non-functional",
            "motif_heuristic_tier": "below_threshold_inactive",
            "is_calibrated_probability": False,
            "is_heuristic": True,
            "signaling_pathway": "None (Predicted Below Threshold)",
            "therapeutic_indication": "None (Experimental assay required)",
        }

    canon = canonicalize(smiles) if isinstance(smiles, str) else None
    mol = Chem.MolFromSmiles(canon) if canon else None
    if mol is None:
        return {
            "mode_of_action": "Unknown",
            "efficacy_class": "Unknown",
            "motif_heuristic_tier": "invalid_structure",
            "is_calibrated_probability": False,
            "is_heuristic": True,
            "signaling_pathway": "None",
            "therapeutic_indication": "N/A",
        }

    has_carboxamide = mol.HasSubstructMatch(_CARBOXAMIDE_RIBOSE)
    has_ribose = has_carboxamide or mol.HasSubstructMatch(_RIBOSE_SMARTS)
    has_non_nuc_agonist = mol.HasSubstructMatch(_AMINOPYRIDINE_DICARBONITRILE)
    has_xanthine = mol.HasSubstructMatch(_XANTHINE_CORE)
    has_triazolo = mol.HasSubstructMatch(_TRIAZOLOTRIAZINE) or mol.HasSubstructMatch(_TRIAZOLOPYRIMIDINE)
    has_quinazoline_urea = mol.HasSubstructMatch(_QUINAZOLINE_UREA)

    if has_carboxamide:
        moa = "Agonist Motif Hypothesis (Carboxamide-Ribose; assay required)"
        eff_class = "Agonist"
        motif_tier = "strong_agonist_motif"
    elif has_ribose:
        moa = "Agonist / Partial Agonist Motif Hypothesis (Ribose Anchor; assay required)"
        eff_class = "Agonist"
        motif_tier = "ribose_agonist_motif"
    elif has_non_nuc_agonist:
        moa = "Non-Nucleoside Agonist Motif Hypothesis (Aminopyridine-Dicarbonitrile; assay required)"
        eff_class = "Agonist"
        motif_tier = "non_nucleoside_agonist_motif"
    elif has_xanthine or has_triazolo or has_quinazoline_urea:
        moa = "Antagonist Motif Hypothesis (Canonical Core; assay required)"
        eff_class = "Antagonist"
        motif_tier = "canonical_antagonist_motif"
    else:
        moa = "Unclassified Non-Canonical Scaffold (Functional Assay Required)"
        eff_class = "Unclassified"
        motif_tier = "unclassified_scaffold"

    if primary_subtype in ("A2A", "A2B"):
        if eff_class == "Agonist":
            pathway = "Canonical Gs-coupled hypothesis -> cAMP elevation (requires functional assay)"
            indication = (
                "Coronary Vasodilation / Immuno-suppression hypothesis"
                if primary_subtype == "A2A"
                else "Tissue Protection / Anti-fibrotic hypothesis"
            )
        elif eff_class == "Antagonist":
            pathway = "Canonical Gs-blockade hypothesis -> basal cAMP maintenance (requires functional assay)"
            indication = (
                "Immuno-Oncology / Parkinson's hypothesis"
                if primary_subtype == "A2A"
                else "Cancer Immunotherapy / Asthma hypothesis"
            )
        else:
            pathway = "Gs-modulatory pathway hypothesis (functional cAMP validation required)"
            indication = "Targeted A2A/A2B Modulation (assay required)"
    else:
        if eff_class == "Agonist":
            pathway = "Canonical Gi/o-coupled hypothesis -> cAMP reduction (requires functional assay)"
            indication = (
                "Anti-Arrhythmic / Analgesia hypothesis"
                if primary_subtype == "A1"
                else "Immuno-modulator hypothesis"
            )
        elif eff_class == "Antagonist":
            pathway = "Canonical Gi-blockade hypothesis -> adenylyl cyclase disinhibition (requires functional assay)"
            indication = (
                "Renoprotection / Diuresis hypothesis"
                if primary_subtype == "A1"
                else "Inflammatory Disease hypothesis"
            )
        else:
            pathway = "Gi/o-modulatory pathway hypothesis (functional cAMP validation required)"
            indication = "Targeted A1/A3 Modulation (assay required)"

    return {
        "mode_of_action": moa,
        "efficacy_class": eff_class,
        "motif_heuristic_tier": motif_tier,
        "is_calibrated_probability": False,
        "is_heuristic": True,
        "signaling_pathway": pathway,
        "therapeutic_indication": indication,
    }
