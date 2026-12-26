"""Reproducible pairwise Needleman-Wunsch sequence identity calculation for human adenosine receptors (Table S4).

Sequences are canonical UniProt entries (P30542, P29274, P29275, P0DMS8), embedded verbatim with SHA-256
checksums so offline execution is 100% deterministic.
Scoring: match = +2, mismatch = -1, linear gap = -2.
7TM helix coordinates are 1-indexed inclusive ranges.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Dict, List, Tuple

from src.config import OUTPUTS_DIR

logger = logging.getLogger(__name__)
V3_OUT = OUTPUTS_DIR / "v3"

MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_SCORE = -2

UNIPROT_RECORDS: Dict[str, Dict[str, object]] = {
    "A1": {
        "accession": "P30542",
        "length": 326,
        "sha256": "1287bf4746a29da750f6c6b98f8c56e324160e07114ae16472b00598f130c4a1",
        "sequence": (
            "MPPSISAFQAAYIGIEVLIALVSVPGNVLVIWAVKVNQALRDATFCFIVSLAVADVAVGALVIPLAILINIGPQTYFHTCLMVACPVLILTQSSILALLAIAVDRYLRVKIPLRYKMVVTPRRAAVAIAGCWILSFVVGLTPMFGWNNLSAVERAWAANGSMGEPVIKCEFEKVISMEYMVYFNFFVWVLPPLLLMVLIYLEVFYLIRKQLNKKVSASSGDPQKYYGKELKIAKSLALILFLFALSWLPLHILNCITLFCPSCHKPSILTYIAIFLTHGNSAMNPIVYAFRIQKFRVTFLKIWNDHFRCQPAPPIDEDLPEERPDD"
        ),
        "tm_ranges": [(12, 32), (48, 68), (78, 98), (128, 147), (174, 196), (237, 259), (268, 289)],
    },
    "A2A": {
        "accession": "P29274",
        "length": 412,
        "sha256": "d1707e447ac7d7fcd10f6f1c1e61754460b8f5e206eedc0ba64747cd49b733f2",
        "sequence": (
            "MPIMGSSVYITVELAIAVLAILGNVLVCWAVWLNSNLQNVTNYFVVSLAAADIAVGVLAIPFAITISTGFCAACHGCLFIACFVLVLTQSSIFSLLAIAIDRYIAIRIPLRYNGLVTGTRAKGIIAICWVLSFAIGLTPMLGWNNCGQPKEGKNHSQGCGEGQVACLFEDVVPMNYMVYFNFFACVLVPLLLMLGVYLRIFLAARRQLKQMESQPLPGERARSTLQKEVHAAKSLAIIVGLFALCWLPLHIINCFTFFCPDCSHAPLWLMYLAIVLSHTNSVVNPFIYAYRIREFRQTFRKIIRSHVLRQQEPFKAAGTSARVLAAHGSDGEQVSLRLNGHPPGVWANGSAPHPERRPNGYALGLVSGGSAQESQGNTGLPDVELLSHELKGVCPEPPGLDDPLAQDGAGVS"
        ),
        "tm_ranges": [(8, 32), (43, 66), (78, 100), (121, 143), (174, 198), (235, 258), (267, 290)],
    },
    "A2B": {
        "accession": "P29275",
        "length": 332,
        "sha256": "9b0eb1971d60d339b3cd6fe79a7b096dc07ae2e03f87daad1da22e8ea2253416",
        "sequence": (
            "MLLETQDALYVALELVIAALSVAGNVLVCAAVGTANTLQTPTNYFLVSLAAADVAVGLFAIPFAITISLGFCTDFYGCLFLACFVLVLTQSSIFSLLAVAVDRYLAICVPLRYKSLVTGTRARGVIAVLWVLAFGIGLTPFLGWNSKDSATNNCTEPWDGTTNESCCLVKCLFENVVPMSYMVYFNFFGCVLPPLLIMLVIYIKIFLVACRQLQRTELMDHSRTTLQREIHAAKSLAMIVGIFALCWLPVHAVNCVTLFQPAQGKNKPKWAMNMAILLSHANSVVNPIVYAYRNRDFRYTFHKIISRYLLCQADVKSGNGQAGVQPALGVGL"
        ),
        "tm_ranges": [(9, 33), (44, 67), (79, 101), (122, 144), (179, 203), (236, 259), (268, 291)],
    },
    "A3": {
        "accession": "P0DMS8",
        "length": 318,
        "sha256": "d04b5492b6834b6082bda39d8e4d2fd37dd159a7c80a5855d173034fd05577e1",
        "sequence": (
            "MPNNSTALSLANVTYITMEIFIGLCAIVGNVLVICVVKLNPSLQTTTFYFIVSLALADIAVGVLVMPLAIVVSLGITIHFYSCLFMTCLLLIFTHASIMSLLAIAVDRYLRVKLTVRYKRVTTHRRIWLALGLCWLVSFLVGLTPMFGWNMKLTSEYHRNVTFLSCQFVSVMRMDYMVYFSFLTWIFIPLVVMCAIYLDIFYIIRNKLSLNLSNSKETGAFYGREFKTAKSLFLVLFLFALSWLPLSIINCIIYFNGEVPQLVLYMGILLSHANSMMNPIVYAYKIKKFKETYLLILKACVVCHPSDSLDTSIEKNSE"
        ),
        "tm_ranges": [(15, 38), (47, 69), (84, 106), (127, 149), (172, 197), (229, 254), (263, 284)],
    },
}

PAIRS: List[Tuple[str, str]] = [
    ("A1", "A2A"),
    ("A1", "A2B"),
    ("A1", "A3"),
    ("A2A", "A2B"),
    ("A2A", "A3"),
    ("A2B", "A3"),
]

EXPECTED_TABLE_S4: Dict[str, Dict[str, float]] = {
    "A1-A2A": {"full_align_pct": 42.5, "full_min_len_pct": 54.3, "tm_align_pct": 56.3, "tm_min_len_pct": 64.9},
    "A1-A2B": {"full_align_pct": 45.2, "full_min_len_pct": 46.6, "tm_align_pct": 52.9, "tm_min_len_pct": 60.9},
    "A1-A3": {"full_align_pct": 48.0, "full_min_len_pct": 49.7, "tm_align_pct": 52.3, "tm_min_len_pct": 59.6},
    "A2A-A2B": {"full_align_pct": 50.2, "full_min_len_pct": 63.9, "tm_align_pct": 71.0, "tm_min_len_pct": 71.4},
    "A2A-A3": {"full_align_pct": 35.4, "full_min_len_pct": 46.5, "tm_align_pct": 51.7, "tm_min_len_pct": 53.9},
    "A2B-A3": {"full_align_pct": 39.8, "full_min_len_pct": 42.8, "tm_align_pct": 45.1, "tm_min_len_pct": 47.3},
}


def _extract_7tm(seq: str, ranges: List[Tuple[int, int]]) -> str:
    return "".join(seq[start - 1 : end] for start, end in ranges)


def needleman_wunsch_identity(
    seq_a: str,
    seq_b: str,
    match: int = MATCH_SCORE,
    mismatch: int = MISMATCH_SCORE,
    gap: int = GAP_SCORE,
) -> Dict[str, object]:
    """Global Needleman-Wunsch alignment with deterministic tie-breaking (diag > up > left)."""
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    tb = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up, 2=left

    for i in range(1, m + 1):
        dp[i][0] = i * gap
        tb[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j * gap
        tb[0][j] = 2

    for i in range(1, m + 1):
        a = seq_a[i - 1]
        dp_i = dp[i]
        dp_prev = dp[i - 1]
        tb_i = tb[i]
        for j in range(1, n + 1):
            sub = match if a == seq_b[j - 1] else mismatch
            diag = dp_prev[j - 1] + sub
            up = dp_prev[j] + gap
            left = dp_i[j - 1] + gap
            if diag >= up and diag >= left:
                dp_i[j] = diag
                tb_i[j] = 0
            elif up >= left:
                dp_i[j] = up
                tb_i[j] = 1
            else:
                dp_i[j] = left
                tb_i[j] = 2

    i, j = m, n
    identities = 0
    aln_len = 0
    while i > 0 or j > 0:
        move = tb[i][j]
        if i > 0 and j > 0 and move == 0:
            if seq_a[i - 1] == seq_b[j - 1]:
                identities += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1
        aln_len += 1

    min_len = min(m, n)
    return {
        "score": int(dp[m][n]),
        "identities": int(identities),
        "alignment_length": int(aln_len),
        "len_a": int(m),
        "len_b": int(n),
        "min_len": int(min_len),
        "align_pct": round(100.0 * identities / aln_len, 1),
        "min_len_pct": round(100.0 * identities / min_len, 1),
    }


def compute_sequence_identity_v3(write_output: bool = True) -> Dict[str, object]:
    for subtype, rec in UNIPROT_RECORDS.items():
        seq = str(rec["sequence"])
        digest = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        if len(seq) != rec["length"] or digest != rec["sha256"]:
            raise ValueError(f"Sequence integrity check failed for {subtype} ({rec['accession']})")

    p2_path = V3_OUT / "phase2_evaluation.json"
    run_id = json.loads(p2_path.read_text(encoding="utf-8"))["run_id"] if p2_path.exists() else "unknown"

    pair_results: Dict[str, Dict[str, object]] = {}
    for a, b in PAIRS:
        ra = UNIPROT_RECORDS[a]
        rb = UNIPROT_RECORDS[b]
        seq_a = str(ra["sequence"])
        seq_b = str(rb["sequence"])
        tm_a = _extract_7tm(seq_a, list(ra["tm_ranges"]))  # type: ignore[arg-type]
        tm_b = _extract_7tm(seq_b, list(rb["tm_ranges"]))  # type: ignore[arg-type]

        full_res = needleman_wunsch_identity(seq_a, seq_b)
        tm_res = needleman_wunsch_identity(tm_a, tm_b)
        pair_key = f"{a}-{b}"
        pair_results[pair_key] = {
            "subtypes": [a, b],
            "accessions": [ra["accession"], rb["accession"]],
            "full_length": full_res,
            "tm7_bundle": tm_res,
            "full_align_pct": full_res["align_pct"],
            "full_min_len_pct": full_res["min_len_pct"],
            "tm_align_pct": tm_res["align_pct"],
            "tm_min_len_pct": tm_res["min_len_pct"],
        }

    payload: Dict[str, object] = {
        "schema": "adeno-sequence-identity/v3",
        "run_id": run_id,
        "algorithm": "Needleman-Wunsch global pairwise alignment (linear gap, tie-break diag > up > left)",
        "scoring": {"match": MATCH_SCORE, "mismatch": MISMATCH_SCORE, "gap": GAP_SCORE},
        "definitions": {
            "align_pct": "100 * identities / alignment_length",
            "min_len_pct": "100 * identities / min(len_a, len_b)",
        },
        "uniprot_records": {
            st: {
                "accession": rec["accession"],
                "length": rec["length"],
                "sha256": rec["sha256"],
                "tm_ranges_1based_inclusive": rec["tm_ranges"],
                "tm7_length": len(_extract_7tm(str(rec["sequence"]), list(rec["tm_ranges"]))),  # type: ignore[arg-type]
            }
            for st, rec in UNIPROT_RECORDS.items()
        },
        "pairs": pair_results,
    }

    if write_output:
        V3_OUT.mkdir(parents=True, exist_ok=True)
        out_path = V3_OUT / "sequence_identity_v3.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Saved %s (%d pairs).", out_path, len(pair_results))
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    res = compute_sequence_identity_v3(write_output=True)
    for k, v in res["pairs"].items():  # type: ignore[union-attr]
        exp = EXPECTED_TABLE_S4[k]
        print(
            f"{k:7s} | full_align={v['full_align_pct']:4.1f} (exp {exp['full_align_pct']:4.1f}) "
            f"| full_min={v['full_min_len_pct']:4.1f} (exp {exp['full_min_len_pct']:4.1f}) "
            f"| tm_align={v['tm_align_pct']:4.1f} (exp {exp['tm_align_pct']:4.1f}) "
            f"| tm_min={v['tm_min_len_pct']:4.1f} (exp {exp['tm_min_len_pct']:4.1f})"
        )
