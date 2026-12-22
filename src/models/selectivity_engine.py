"""Pharmacological selectivity spectrum and uncertainty-aware pairwise differential calculations."""
import math
from typing import Any, Dict

from src.config import SUBTYPES

SUBTYPE_PAIRS = [
    ("A1", "A2A"),
    ("A1", "A2B"),
    ("A1", "A3"),
    ("A2A", "A2B"),
    ("A2A", "A3"),
    ("A2B", "A3"),
]


def compute_selectivity_spectrum(
    predictions: Dict[str, float],
    canon_smiles: str = "",
    in_domain: bool = True,
) -> Dict[str, Any]:
    """Compute subtype rank hierarchy, selectivity margin, and pairwise pChEMBL deltas."""
    valid_scores = {
        s: float(predictions[s])
        for s in SUBTYPES
        if s in predictions and predictions[s] is not None
    }

    ranked = sorted(valid_scores.keys(), key=lambda s: valid_scores[s], reverse=True)
    best_target = ranked[0] if ranked else "N/A"
    top_score = valid_scores[ranked[0]] if ranked else 0.0

    if not in_domain:
        margin = 0.0
        margin_fold = 1.0
        classification = "Outside Applicability Domain (Extrapolation / Non-Adenosine Scaffold)"
    elif top_score < 5.0:
        margin = 0.0
        margin_fold = 1.0
        classification = "Inactive / Sub-micromolar Non-binder (pChEMBL < 5.0)"
    elif len(ranked) >= 2:
        runner_up = valid_scores[ranked[1]]
        margin = max(0.0, top_score - runner_up)
        margin_fold = 10.0 ** margin
        if margin >= 2.0:
            classification = f"Human {ranked[0]} Highly Selective ({margin_fold:.1f}x margin)"
        elif margin >= 1.0:
            classification = f"Human {ranked[0]} Subtype-Selective ({margin_fold:.1f}x margin)"
        elif margin >= 0.5:
            classification = f"Human {ranked[0]} Preferring ({margin_fold:.1f}x margin)"
        else:
            classification = f"Pan-Adenosine / Multi-Target ({margin_fold:.1f}x delta)"
    else:
        margin = 0.0
        margin_fold = 1.0
        classification = "Equipotent Profile"

    pairwise: Dict[str, float] = {}
    for sub_a, sub_b in SUBTYPE_PAIRS:
        val_a = valid_scores.get(sub_a)
        val_b = valid_scores.get(sub_b)
        if val_a is not None and val_b is not None:
            pairwise[f"{sub_a}_vs_{sub_b}"] = round(val_a - val_b, 3)

    return {
        "best_target": best_target,
        "rank_hierarchy": ranked,
        "selectivity_margin": round(margin, 3),
        "selectivity_fold": round(margin_fold, 2),
        "classification": classification,
        "pairwise_deltas": pairwise,
    }


def compute_selectivity_spectrum_v3(
    predictions: Dict[str, float],
    intervals: Dict[str, Dict[str, float]],
    ad_by_subtype: Dict[str, Dict[str, Any]],
    threshold: float = 6.0,
) -> Dict[str, Any]:
    """Uncertainty-aware selectivity classification using subtype-specific AD, interval overlap, and LCB margin."""
    valid = {
        s: float(predictions[s])
        for s in SUBTYPES
        if s in predictions and predictions[s] is not None
    }
    ranked = sorted(valid.keys(), key=lambda s: valid[s], reverse=True)
    best = ranked[0] if ranked else "N/A"
    top_val = valid[best] if best in valid else 0.0
    top_ad = bool(ad_by_subtype.get(best, {}).get("in_domain", False))

    point_margin = 0.0
    margin_fold = 1.0
    lcb_margin = None
    prob_sup = None
    ci_overlap = True

    if len(ranked) >= 2:
        runner = ranked[1]
        run_val = valid[runner]
        point_margin = max(0.0, top_val - run_val)
        margin_fold = 10.0 ** point_margin

        iv_top = intervals.get(best, {})
        iv_run = intervals.get(runner, {})
        if "lower" in iv_top and "upper" in iv_run:
            lcb_margin = float(iv_top["lower"]) - float(iv_run["upper"])
            ci_overlap = lcb_margin <= 0.0
            sig_top = max(0.05, (float(iv_top["upper"]) - float(iv_top["lower"])) / 3.29)
            sig_run = max(0.05, (float(iv_run["upper"]) - float(iv_run["lower"])) / 3.29)
            z = (top_val - run_val) / math.sqrt(sig_top ** 2 + sig_run ** 2)
            prob_sup = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    claims_by_subtype = {
        s: str(intervals.get(s, {}).get("claim_scope", "unknown"))
        for s in SUBTYPES
        if s in valid
    }
    contains_empirical = any("empirical" in v.lower() for v in claims_by_subtype.values())
    sep_suffix = (
        "(Non-Overlapping 90% Interval - Empirical/Marginal Only)"
        if contains_empirical
        else "(Non-Overlapping Marginal 90% CI)"
    )

    if not top_ad or top_val < float(threshold):
        classification = "Inactive or Out of Domain"
    elif lcb_margin is not None and lcb_margin > 0.0 and point_margin >= 2.0:
        classification = f"Highly Selective {sep_suffix}"
    elif lcb_margin is not None and lcb_margin > 0.0 and point_margin >= 1.0:
        classification = f"Subtype-Selective {sep_suffix}"
    elif lcb_margin is not None and lcb_margin > 0.0:
        classification = f"Statistically Separated Preference {sep_suffix}"
    elif point_margin >= 0.5:
        classification = "Tentative Preference (Overlapping 90% CI - Not Statistically Separated)"
    else:
        classification = "Pan-Adenosine / Equipotent (Overlapping 90% CI)"

    pairwise: Dict[str, float] = {}
    for sub_a, sub_b in SUBTYPE_PAIRS:
        if sub_a in valid and sub_b in valid:
            pairwise[f"{sub_a}_vs_{sub_b}"] = round(valid[sub_a] - valid[sub_b], 3)

    interval_note = (
        "Intervals are empirical calibration only (A2A/A2B/A3, not finite-sample conformal) "
        "and marginal 90% only (A1 >=7.5 tail under-covers at 81.7%)."
        if contains_empirical
        else "Marginal 90% intervals only; does not imply conditional/tail 90% coverage."
    )

    return {
        "best_target": best,
        "best_target_in_domain": top_ad,
        "rank_hierarchy": ranked,
        "point_margin": round(point_margin, 3),
        "selectivity_fold": round(margin_fold, 2),
        "lcb_margin": round(lcb_margin, 3) if lcb_margin is not None else None,
        "intervals_overlap": bool(ci_overlap),
        "approx_prob_superiority": round(prob_sup, 4) if prob_sup is not None else None,
        "classification": classification,
        "calibration_claims_by_subtype": claims_by_subtype,
        "contains_empirical_only_intervals": bool(contains_empirical),
        "interval_calibration_note": interval_note,
        "pairwise_deltas": pairwise,
        "threshold_used": float(threshold),
    }
