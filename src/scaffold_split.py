import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.config import CANONICAL_DATA_DIR, MODELABLE_ENDPOINT_TASKS, SUBTYPES

logger = logging.getLogger(__name__)


def _murcko_scaffold_smiles(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES without chirality."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return "__INVALID__"
    try:
        scaf_smiles = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not scaf_smiles:
            mol_copy = Chem.Mol(mol)
            Chem.RemoveStereochemistry(mol_copy)
            return Chem.MolToSmiles(mol_copy, canonical=True)
        return scaf_smiles
    except Exception as exc:
        logger.warning("Murcko scaffold extraction failed for %r: %s", smiles, exc)
        return "__INVALID__"


def _partition_scaffolds(
    scaffold_keys: list[str],
    groups_map: dict[str, list],
    n_total: int,
    test_size: float,
    random_state: int,
) -> tuple[list, list]:
    rng = random.Random(random_state)
    ordered_keys = sorted(scaffold_keys)
    rng.shuffle(ordered_keys)

    n_test_target = int(round(test_size * n_total))
    train_items: list = []
    test_items: list = []
    test_count = 0

    for scaf in ordered_keys:
        items = groups_map[scaf]
        if test_count < n_test_target:
            remaining = n_test_target - test_count
            if len(items) <= remaining or (rng.random() * n_test_target < remaining):
                test_items.extend(items)
                test_count += len(items)
            else:
                train_items.extend(items)
        else:
            train_items.extend(items)

    return train_items, test_items


def scaffold_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    smiles_col: str = "smiles",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically partition a dataframe so whole Murcko scaffolds stay together."""
    if smiles_col not in df.columns:
        raise ValueError(f"Dataframe must contain the column: '{smiles_col}'")

    scaffolds = df[smiles_col].apply(_murcko_scaffold_smiles)
    df_copy = df.copy()
    df_copy["_scaffold"] = scaffolds

    scaffold_to_indices: dict[str, list[int]] = {}
    for i, scaf in enumerate(df_copy["_scaffold"].tolist()):
        scaffold_to_indices.setdefault(scaf, []).append(i)

    train_indices, test_indices = _partition_scaffolds(
        list(scaffold_to_indices.keys()),
        scaffold_to_indices,
        len(df_copy),
        test_size,
        random_state,
    )

    train_df = df_copy.iloc[train_indices].drop(columns=["_scaffold"]).reset_index(drop=True)
    test_df = df_copy.iloc[test_indices].drop(columns=["_scaffold"]).reset_index(drop=True)
    return train_df, test_df


def split_smiles_globally(
    smiles_list: list | pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[set[str], set[str]]:
    """Deterministically split unique SMILES globally by Bemis-Murcko scaffolds."""
    unique_smiles = sorted(set(smiles_list))
    scaffold_to_smiles: dict[str, list[str]] = {}
    for smiles in unique_smiles:
        scaf = _murcko_scaffold_smiles(smiles)
        scaffold_to_smiles.setdefault(scaf, []).append(smiles)

    train_items, test_items = _partition_scaffolds(
        list(scaffold_to_smiles.keys()),
        scaffold_to_smiles,
        len(unique_smiles),
        test_size,
        random_state,
    )
    return set(train_items), set(test_items)


def _deterministic_hash(text: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()


def build_global_group_split(
    canonical_df: pd.DataFrame,
    seed: int = 20260815,
    out_path: Path | None = None,
    n_cv_folds: int = 5,
    fractions: tuple[float, float, float] = (0.64, 0.16, 0.20),
) -> dict[str, Any]:
    """Build ONE leak-free global connected-component split across ALL endpoints and molecules.

    Unions any two entities sharing `inchikey14` (tautomer connectivity) OR `murcko_scaffold`.
    Partitions whole connected components into `train_fit` (64%), `train_calib` (16%), and `test` (20%)
    using multi-cell balanced greedy assignment, plus 5 grouped CV folds inside `train_fit`.
    """
    if out_path is None:
        out_path = CANONICAL_DATA_DIR / "global_split_v3.json"

    f_tr, f_cal, f_te = fractions
    if abs((f_tr + f_cal + f_te) - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {fractions}")

    ent_df = (
        canonical_df[
            [
                "entity_id",
                "canonical_smiles",
                "canonical_tautomer_smiles",
                "inchikey14",
                "murcko_scaffold",
            ]
        ]
        .drop_duplicates(subset=["entity_id"])
        .sort_values("entity_id")
        .reset_index(drop=True)
    )
    entities = ent_df["entity_id"].tolist()
    ent_to_idx = {e: i for i, e in enumerate(entities)}
    n_ent = len(entities)

    parent = list(range(n_ent))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_ik14: dict[str, int] = {}
    by_scaf: dict[str, int] = {}
    for i, row in enumerate(ent_df.itertuples(index=False)):
        ik14 = str(row.inchikey14).strip()
        scaf = str(row.murcko_scaffold).strip()
        if ik14:
            if ik14 in by_ik14:
                union(i, by_ik14[ik14])
            else:
                by_ik14[ik14] = i
        if scaf:
            if scaf in by_scaf:
                union(i, by_scaf[scaf])
            else:
                by_scaf[scaf] = i

    comp_members: dict[int, list[int]] = {}
    for i in range(n_ent):
        comp_members.setdefault(find(i), []).append(i)

    # Assign deterministic human-auditable group_id per component
    group_ids: dict[str, list[str]] = {}
    entity_to_group: dict[str, str] = {}
    for _, idxs in sorted(comp_members.items(), key=lambda kv: kv[0]):
        ik_vals = sorted({str(ent_df.iloc[i]["inchikey14"]) for i in idxs if str(ent_df.iloc[i]["inchikey14"])})
        sc_vals = sorted({str(ent_df.iloc[i]["murcko_scaffold"]) for i in idxs if str(ent_df.iloc[i]["murcko_scaffold"])})
        min_ik = ik_vals[0] if ik_vals else "NOIK"
        min_sc_hash = hashlib.sha256((sc_vals[0] if sc_vals else "NOSCAF").encode("utf-8")).hexdigest()[:8]
        gid = f"GRP_{min_ik}_{min_sc_hash}"
        if gid in group_ids:
            gid = f"{gid}_{len(group_ids)}"
        e_list = sorted(entities[i] for i in idxs)
        group_ids[gid] = e_list
        for e in e_list:
            entity_to_group[e] = gid

    # Count per-(task, subtype) membership for each component (for balanced greedy assignment)
    model_df = canonical_df[canonical_df["endpoint_task"].isin(MODELABLE_ENDPOINT_TASKS)]
    all_cells = sorted({(r.endpoint_task, r.target_subtype) for r in model_df[["endpoint_task", "target_subtype"]].drop_duplicates().itertuples(index=False)})
    cell_totals = {c: 0 for c in all_cells}
    comp_cell_counts: dict[str, dict[tuple[str, str], int]] = {gid: {} for gid in group_ids}
    comp_total_rows: dict[str, int] = {gid: 0 for gid in group_ids}

    for r in model_df[["entity_id", "endpoint_task", "target_subtype"]].itertuples(index=False):
        gid = entity_to_group[r.entity_id]
        c = (r.endpoint_task, r.target_subtype)
        comp_cell_counts[gid][c] = comp_cell_counts[gid].get(c, 0) + 1
        comp_total_rows[gid] += 1
        cell_totals[c] += 1

    parts = ["train_fit", "train_calib", "test"]
    part_fracs = {"train_fit": f_tr, "train_calib": f_cal, "test": f_te}
    cell_targets = {
        c: {p: max(1.0, cell_totals[c] * part_fracs[p]) for p in parts}
        for c in all_cells
    }
    cell_current = {c: {p: 0 for p in parts} for c in all_cells}
    ent_current = {p: 0 for p in parts}
    ent_targets = {p: max(1.0, n_ent * part_fracs[p]) for p in parts}

    rare_cells = {c for c in all_cells if cell_totals[c] < 600}

    def _comp_sort_key(gid: str) -> tuple[int, int, str]:
        touches_rare = 1 if any(c in rare_cells for c in comp_cell_counts[gid]) else 0
        # Rare functional components first (largest first), then remaining components (largest first)
        return (-touches_rare, -comp_total_rows[gid], -len(group_ids[gid]), _deterministic_hash(gid, seed))

    ordered_gids = sorted(group_ids.keys(), key=_comp_sort_key)
    entity_to_part: dict[str, str] = {}
    group_to_part: dict[str, str] = {}

    for gid in ordered_gids:
        best_part = None
        best_cost = float("inf")
        c_counts = comp_cell_counts[gid]
        n_mols = len(group_ids[gid])
        for p in parts:
            # Squared relative overshoot/shortfall cost across touched cells + global entity count
            cost = 0.0
            for c, cnt in c_counts.items():
                w = 4.0 if c in rare_cells else 1.0
                tgt = cell_targets[c][p]
                cur = cell_current[c][p]
                # Penalize assigning to a partition that is already over-filled relative to target
                old_err = ((cur - tgt) / tgt) ** 2
                new_err = ((cur + cnt - tgt) / tgt) ** 2
                cost += w * (new_err - old_err)
            old_e = ((ent_current[p] - ent_targets[p]) / ent_targets[p]) ** 2
            new_e = ((ent_current[p] + n_mols - ent_targets[p]) / ent_targets[p]) ** 2
            cost += 1.5 * (new_e - old_e)
            if cost < best_cost:
                best_cost = cost
                best_part = p

        assert best_part is not None
        group_to_part[gid] = best_part
        ent_current[best_part] += n_mols
        for c, cnt in c_counts.items():
            cell_current[c][best_part] += cnt
        for e in group_ids[gid]:
            entity_to_part[e] = best_part

    # Assign 5 grouped CV folds strictly inside train_fit
    tr_gids = sorted(
        [gid for gid, p in group_to_part.items() if p == "train_fit"],
        key=lambda g: (-comp_total_rows[g], -len(group_ids[g]), _deterministic_hash(f"cv:{g}", seed)),
    )
    fold_cell_current = {c: [0] * n_cv_folds for c in all_cells}
    fold_ent_current = [0] * n_cv_folds
    group_to_fold: dict[str, int] = {}
    entity_to_cv_fold: dict[str, int] = {}

    for gid in tr_gids:
        c_counts = comp_cell_counts[gid]
        n_mols = len(group_ids[gid])
        best_f = 0
        best_score = float("inf")
        for f_idx in range(n_cv_folds):
            score = 0.0
            for c, cnt in c_counts.items():
                tgt = max(1.0, cell_current[c]["train_fit"] / n_cv_folds)
                w = 3.0 if c in rare_cells else 1.0
                cur = fold_cell_current[c][f_idx]
                score += w * ((((cur + cnt - tgt) / tgt) ** 2) - (((cur - tgt) / tgt) ** 2))
            etgt = max(1.0, ent_current["train_fit"] / n_cv_folds)
            score += (((fold_ent_current[f_idx] + n_mols - etgt) / etgt) ** 2) - (((fold_ent_current[f_idx] - etgt) / etgt) ** 2)
            if score < best_score:
                best_score = score
                best_f = f_idx
        group_to_fold[gid] = best_f
        fold_ent_current[best_f] += n_mols
        for c, cnt in c_counts.items():
            fold_cell_current[c][best_f] += cnt
        for e in group_ids[gid]:
            entity_to_cv_fold[e] = best_f

    # Hard zero-leakage verification across ALL 6 identity keys
    key_cols = [
        "entity_id",
        "canonical_smiles",
        "canonical_tautomer_smiles",
        "inchikey14",
        "murcko_scaffold",
    ]
    ent_df["partition"] = ent_df["entity_id"].map(entity_to_part)
    ent_df["group_id"] = ent_df["entity_id"].map(entity_to_group)
    overlap_report: dict[str, dict[str, int]] = {}
    for col in key_cols + ["group_id"]:
        sets = {
            p: {str(v) for v in ent_df.loc[ent_df["partition"] == p, col].tolist() if str(v)}
            for p in parts
        }
        ov = {
            "train_fit_vs_train_calib": len(sets["train_fit"] & sets["train_calib"]),
            "train_fit_vs_test": len(sets["train_fit"] & sets["test"]),
            "train_calib_vs_test": len(sets["train_calib"] & sets["test"]),
        }
        overlap_report[col] = ov
        if any(v > 0 for v in ov.values()):
            raise RuntimeError(f"LEAKAGE DETECTED in global_split_v3 on {col}: {ov}")

    # Deterministic SHA-256 digest of entity->partition mapping
    digest_h = hashlib.sha256()
    for e in sorted(entity_to_part):
        digest_h.update(f"{e}|{entity_to_part[e]}|{entity_to_cv_fold.get(e, -1)}\n".encode("utf-8"))
    split_sha256 = digest_h.hexdigest()

    per_cell_counts = {
        f"{c[0]}:{c[1]}": {
            "train_fit": int(cell_current[c]["train_fit"]),
            "train_calib": int(cell_current[c]["train_calib"]),
            "test": int(cell_current[c]["test"]),
            "total": int(cell_totals[c]),
        }
        for c in all_cells
    }

    split_payload = {
        "schema": "adeno-global-split/v3",
        "seed": int(seed),
        "n_cv_folds": int(n_cv_folds),
        "fractions": {"train_fit": f_tr, "train_calib": f_cal, "test": f_te},
        "split_sha256": split_sha256,
        "legacy_split_status": "data/processed/global_split.json is development-only and unused",
        "n_entities_total": int(n_ent),
        "n_connected_components": int(len(group_ids)),
        "partition_entity_counts": {p: int(ent_current[p]) for p in parts},
        "per_cell_counts": per_cell_counts,
        "overlap_verification": overlap_report,
        "train_fit": sorted(e for e, p in entity_to_part.items() if p == "train_fit"),
        "train_calib": sorted(e for e, p in entity_to_part.items() if p == "train_calib"),
        "test": sorted(e for e, p in entity_to_part.items() if p == "test"),
        "entity_to_group": entity_to_group,
        "entity_to_cv_fold": entity_to_cv_fold,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    logger.info(
        "Saved leak-free global_split_v3 to %s (entities=%d, components=%d, sha256=%s, zero overlap verified).",
        out_path,
        n_ent,
        len(group_ids),
        split_sha256[:12],
    )
    return split_payload
