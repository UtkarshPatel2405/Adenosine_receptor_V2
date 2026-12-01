"""Batch CSV/TXT/SMI parsing and prepared local PDB structure resolution utilities."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.chem_utils import canonicalize
from src.config import STRUCTURES_DIR
from src.presets import PREPARED_LOCAL_PDB_CATALOG

SMILES_HEADER_ALIASES = {
    "smiles",
    "canonical_smiles",
    "isomeric_smiles",
    "smi",
    "mol_smiles",
    "compound_smiles",
    "ligand_smiles",
    "structure",
    "input_smiles",
}

NAME_HEADER_ALIASES = {
    "name",
    "id",
    "compound_id",
    "mol_id",
    "ligand",
    "title",
    "chembl_id",
    "molecule_chembl_id",
}


def parse_batch_upload_text(raw_text: str) -> Dict[str, Any]:
    """Parse SMILES list from CSV, TSV, SMI, or plain text with or without a 'SMILES' header."""
    if not isinstance(raw_text, str):
        return {"smiles_list": [], "detected_column": None, "has_header": False, "rows_parsed": 0}

    cleaned_text = raw_text.lstrip("\ufeff").strip()
    if not cleaned_text:
        return {"smiles_list": [], "detected_column": None, "has_header": False, "rows_parsed": 0}

    lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    if not lines:
        return {"smiles_list": [], "detected_column": None, "has_header": False, "rows_parsed": 0}

    first_line = lines[0]
    delimiter: Optional[str] = None
    if "\t" in first_line:
        delimiter = "\t"
    elif "," in first_line:
        delimiter = ","
    elif ";" in first_line:
        delimiter = ";"

    if delimiter is None:
        tokens_row0 = first_line.split()
        first_tok_lower = tokens_row0[0].strip().lower()
        has_header = first_tok_lower in SMILES_HEADER_ALIASES and canonicalize(tokens_row0[0]) is None
        start_idx = 1 if has_header else 0
        out: List[str] = []
        for ln in lines[start_idx:]:
            parts = ln.split()
            if parts:
                out.append(parts[0].strip())
        return {
            "smiles_list": out,
            "detected_column": tokens_row0[0] if has_header else "Column 1 (headerless)",
            "has_header": has_header,
            "rows_parsed": len(out),
        }

    reader = csv.reader(io.StringIO(cleaned_text), delimiter=delimiter)
    rows = [[cell.strip() for cell in row] for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return {"smiles_list": [], "detected_column": None, "has_header": False, "rows_parsed": 0}

    row0 = rows[0]
    row0_lower = [c.lower() for c in row0]

    alias_idx: Optional[int] = None
    for idx, col_name in enumerate(row0_lower):
        if col_name in SMILES_HEADER_ALIASES:
            alias_idx = idx
            break

    if alias_idx is not None:
        smiles_out = [r[alias_idx].strip() for r in rows[1:] if len(r) > alias_idx and r[alias_idx].strip()]
        return {
            "smiles_list": smiles_out,
            "detected_column": row0[alias_idx],
            "has_header": True,
            "rows_parsed": len(smiles_out),
        }

    row0_valid_cols = [idx for idx, val in enumerate(row0) if val and canonicalize(val) is not None]
    has_header = len(row0_valid_cols) == 0 and len(rows) > 1
    data_rows = rows[1:] if has_header else rows

    max_cols = max((len(r) for r in data_rows), default=1)
    sample_rows = data_rows[: min(25, len(data_rows))]
    best_col = 0
    best_valid = -1
    for col_i in range(max_cols):
        valid_hits = 0
        for r in sample_rows:
            if col_i < len(r) and r[col_i] and canonicalize(r[col_i]) is not None:
                valid_hits += 1
        if valid_hits > best_valid:
            best_valid = valid_hits
            best_col = col_i

    smiles_out = [
        r[best_col].strip()
        for r in data_rows
        if best_col < len(r) and r[best_col].strip()
    ]
    col_label = row0[best_col] if has_header and best_col < len(row0) else f"Column {best_col + 1} (auto-detected)"
    return {
        "smiles_list": smiles_out,
        "detected_column": col_label,
        "has_header": has_header,
        "rows_parsed": len(smiles_out),
    }


def list_prepared_local_pdbs() -> List[Dict[str, Any]]:
    """Return metadata and on-disk availability for the prepared local receptor PDB structures."""
    items: List[Dict[str, Any]] = []
    for entry in PREPARED_LOCAL_PDB_CATALOG:
        pdb_id = entry["PDB ID"]
        filename = entry["File"]
        path = STRUCTURES_DIR / filename
        exists = path.is_file() and path.stat().st_size > 100
        size_kb = round(path.stat().st_size / 1024.0, 1) if exists else 0.0
        row = dict(entry)
        row["available_local"] = exists
        row["size_kb"] = size_kb
        row["download_url"] = f"/api/structures/{pdb_id}"
        items.append(row)
    return items


def resolve_local_pdb_path(pdb_id: str) -> Optional[Path]:
    """Safely resolve a whitelisted PDB ID (e.g. '4EIY' or 'AF-P29275') to its prepared local file."""
    if not isinstance(pdb_id, str) or not pdb_id.strip():
        return None
    norm = pdb_id.strip().upper()
    if norm.endswith(".PDB"):
        norm = norm[:-4]

    allowed = {entry["PDB ID"].upper(): entry["File"] for entry in PREPARED_LOCAL_PDB_CATALOG}
    filename = allowed.get(norm)
    if not filename:
        return None

    target = (STRUCTURES_DIR / filename).resolve()
    if not target.is_file() or target.parent != STRUCTURES_DIR.resolve():
        return None
    return target
