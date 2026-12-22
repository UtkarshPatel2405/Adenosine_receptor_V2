"""Deterministic 2D SMARTS pharmacophore motif heuristic for orthosteric pocket hypotheses."""
from typing import Any, Dict

from rdkit import Chem
from rdkit.Chem import Lipinski

from src.chem_utils import canonicalize

_EXOCYCLIC_NH = Chem.MolFromSmarts("[#6;a][NH2,NH1X3;!$(NC=O);!$(NS=O)]")
_RING_HBA_N = Chem.MolFromSmarts("[nX2]")
_XANTHINE_CORE = Chem.MolFromSmarts("O=c1[#7;r6]c(=O)c2[#7;r5]c[#7;r5]c2[#7;r6]1")
_PURINE_N7 = Chem.MolFromSmarts("n1cnc2ncncc12")
_PURINE_NH = Chem.MolFromSmarts("c1nc2[nH]cnc2n1")
_RIBOSE_SMARTS = Chem.MolFromSmarts("C1OC(CO)C(O)C1O")
_CARBOXAMIDE_RIBOSE = Chem.MolFromSmarts("C1OC(C(=O)N)C(O)C1O")


def analyze_pocket_interactions(smiles: str, primary_subtype: str) -> Dict[str, Any]:
    """Screen 2D SMARTS motifs corresponding to orthosteric adenosine receptor residues (heuristic only)."""
    canon = canonicalize(smiles) if isinstance(smiles, str) else None
    mol = Chem.MolFromSmiles(canon) if canon else None
    if mol is None:
        return {
            "asn_anchor_hbond": False,
            "trp_toggle_switch": False,
            "phe_pi_stacking": False,
            "chiral_centers": [],
            "stereocenter_count": 0,
            "chiral_alert": "Invalid structure",
            "is_heuristic": True,
        }

    # Non-tautological Asn6.55 anchor motif: bidentate exocyclic NH + distinct aromatic ring HBA N, OR xanthine core
    exo_matches = mol.GetSubstructMatches(_EXOCYCLIC_NH)
    exo_n_idx = {m[1] for m in exo_matches}
    ring_n_matches = mol.GetSubstructMatches(_RING_HBA_N)
    distinct_ring_hba = any(m[0] not in exo_n_idx for m in ring_n_matches)
    has_xanthine = mol.HasSubstructMatch(_XANTHINE_CORE)
    asn_anchor = bool((bool(exo_n_idx) and distinct_ring_hba) or has_xanthine)

    has_purine = mol.HasSubstructMatch(_PURINE_N7) or mol.HasSubstructMatch(_PURINE_NH)
    has_ribose = mol.HasSubstructMatch(_RIBOSE_SMARTS) or mol.HasSubstructMatch(_CARBOXAMIDE_RIBOSE)
    trp_toggle = bool(has_purine and has_ribose)

    phe_stacking = int(Lipinski.NumAromaticRings(mol)) >= 2

    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    chiral_count = len(chiral_centers)
    n_unassigned = sum(1 for _, lbl in chiral_centers if lbl == "?")
    if chiral_count >= 3 and n_unassigned > 0:
        chiral_alert = (
            f"{chiral_count} stereocenters detected ({n_unassigned} unassigned '?'): "
            "assign exact 3D configuration before interpreting potency."
        )
    elif chiral_count >= 3:
        chiral_alert = (
            f"{chiral_count} assigned stereocenters detected: stereochemistry strongly modulates "
            "adenosine receptor affinity (confirm enantiomeric purity experimentally)."
        )
    elif chiral_count > 0:
        chiral_alert = f"{chiral_count} stereocenter(s) detected ({n_unassigned} unassigned '?')."
    else:
        chiral_alert = "Achiral structure."

    asn_res_name = {
        "A1": "Asn254 (6.55)",
        "A2A": "Asn253 (6.55)",
        "A2B": "Asn254 (6.55)",
        "A3": "Asn250 (6.55)",
    }.get(primary_subtype, "Asn6.55")
    trp_res_name = {
        "A1": "Trp247 (6.48)",
        "A2A": "Trp246 (6.48)",
        "A2B": "Trp247 (6.48)",
        "A3": "Trp243 (6.48)",
    }.get(primary_subtype, "Trp6.48")

    return {
        "asn_anchor_hbond": asn_anchor,
        "asn_residue": asn_res_name,
        "trp_toggle_switch": trp_toggle,
        "trp_residue": trp_res_name,
        "phe_pi_stacking": phe_stacking,
        "chiral_centers": chiral_centers,
        "stereocenter_count": chiral_count,
        "unassigned_stereocenters": n_unassigned,
        "chiral_alert": chiral_alert,
        "is_heuristic": True,
    }
