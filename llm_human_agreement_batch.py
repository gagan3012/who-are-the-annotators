# /// script
# dependencies = [
#     "tqdm",
#     "openai>=1.0.0",
#     "python-dotenv",
#     "pandas>=1.0.0",
#     "azure-storage-blob",
#     "azure-identity",
# ]
# ///

"""
LLM-Human Agreement Pipeline (Batch) - Azure OpenAI Batch API.

Uses the Azure Batch API for the subtask-matching step so that all
papers' matching prompts are submitted in a single batch job rather
than called one-by-one.

Pipeline:
1. Load LLM extractions (per-paper JSON)
2. Convert human CSV -> JSON (deterministic, no LLM)
3. Match subtasks via Azure Batch API (one batch for ALL papers)
4. Calculate field-level agreement scores

Usage:
    python llm_human_agreement_batch.py \\
        --work_dir /path/to/workspace \\
        --model_id gpt-4.1 \\
        --use_blob
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from azure_openai_api import AzureOpenAIApi
from human_csv_to_json import convert_csv_for_paper
from subtask_matcher import (
    build_subtask_matching_prompt,
    build_simple_matching_prompt,
    match_subtasks_heuristic,
    create_aligned_results,
)
from validation import validate_experiment, FIELDS


# =============================================================================
# FILENAME PARSING
# =============================================================================

PAPER_PREFIX_RE = re.compile(r"^(?P<base>\d{4}\.[A-Za-z0-9-]+\.[A-Za-z0-9]+)")


def parse_json_filename(json_path: Path) -> Tuple[str, str, List[str]]:
    """Parse JSON filename -> (prefix, base_id, annotators)."""
    prefix = json_path.name.replace("_annotations.json", "")
    m = PAPER_PREFIX_RE.match(prefix)
    if not m:
        return prefix, prefix, []
    base_id = m.group("base")
    rest = prefix[len(base_id) :]
    if rest.startswith("-"):
        rest = rest[1:]
    annotators = [a for a in rest.split("-") if a] if rest else []
    return prefix, base_id, annotators


# =============================================================================
# LOADERS
# =============================================================================


def load_llm_extraction(json_path: Path) -> Optional[dict]:
    try:
        return json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    except Exception as e:
        print(f"Failed to load {json_path.name}: {e}")
        return None


def load_human_csv(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(
        csv_path, sep=",", engine="python", quotechar='"', on_bad_lines="warn"
    )


def get_human_experiments_for_paper(
    human_df: pd.DataFrame,
    paper_id: str,
    annotator: Optional[str] = None,
) -> List[dict]:
    experiments = convert_csv_for_paper(human_df, paper_id, annotator)
    return [validate_experiment(exp) for exp in experiments]


# =============================================================================
# AGREEMENT CALCULATION  — comprehensive normalization + fuzzy matching
# =============================================================================

_INT_RE = re.compile(r"\d+")

# Fields where "Not reported" should be treated as "No"
_NOT_REPORTED_AS_NO = {
    "age_reported", "gender_reported", "nation_origin_reported",
    "nation_residence_reported", "education_reported",
    "political_orientation_reported",
    "quality_control_filtering",
    "guidelines_released",
    "annotator_training",
}

# Fields where "Not reported" (and "No") should be treated as "NA"
_NOT_REPORTED_AS_NA = {
    "crowd_qualifications_screening",
    "disagreement_resolution_adjudication",
}

# Fields where numeric-token overlap is an acceptable match
_NUMERIC_TOKEN_FIELDS = {
    "total_annotated_items", "total_annotators",
    "annotators_per_item", "items_per_annotator",
    "compensation", "iaa_value",
}


def _to_lower(v) -> str:
    """Convert to lowercase stripped string."""
    if v is None:
        return ""
    return str(v).strip().lower()


_K_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[kK]\b")

def _int_tokens(x) -> set:
    """Extract integer tokens from a value (handles lists, strings, numbers).
    Also expands K-suffix notation (e.g. '27.9K' -> '27900') and strips commas."""
    if x is None:
        return set()
    if isinstance(x, list):
        x = " ".join(str(v) for v in x if v is not None)
    raw = str(x)
    # Expand K-suffix values
    for m in _K_RE.finditer(raw):
        try:
            expanded = int(float(m.group(1)) * 1000)
            raw += f" {expanded}"
        except (ValueError, OverflowError):
            pass
    # Strip commas (e.g. "2,864" -> "2864")
    raw = raw.replace(",", "")
    toks = _INT_RE.findall(raw)
    out = set()
    for t in toks:
        out.add(t)
        stripped = t.lstrip("0") or "0"
        out.add(stripped)
    return out


def _normalize_iaa_metric(raw: str) -> str:
    """Map an IAA metric string to its canonical form."""
    v = raw.strip().lower()
    if not v or v in ("not reported", "nr", "none", "n/a"):
        return "not reported"
    if "fleiss" in v:
        return "fleiss' \u03ba"
    if "cohen" in v:
        return "cohen's \u03ba"
    if "krippendorff" in v:
        return "krippendorff's \u03b1"
    if v in ("f1", "f1-score", "f1 score", "f1 agreement", "f-1",
             "f-score", "macro f1", "micro f1", "weighted f1"):
        return "f1 agreement"
    if "pearson" in v:
        return "pearson"
    if "spearman" in v:
        return "spearman"
    if "kendall" in v:
        return "kendall's tau"
    if "majority" in v:
        return "majority agreement"
    if any(kw in v for kw in ("total agreement", "percent agreement",
                               "percentage agreement", "exact agreement",
                               "accuracy", "observed agreement",
                               "raw agreement")):
        return "total agreement"
    return "other"


def _normalize_iaa_value(raw: str) -> str:
    """Normalize an IAA value to a canonical numeric string."""
    s = raw.strip()
    if s.lower() in ("na", "n/a", "not reported", "nr", "none", ""):
        return "na"
    # Strip percentage sign and handle "49.4%" → "49.4" etc.
    s_clean = s.rstrip("%").strip()
    try:
        from decimal import Decimal, ROUND_HALF_UP
        d = Decimal(s_clean).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        out = format(d, "f").rstrip("0").rstrip(".")
        return out if out else "0"
    except Exception:
        return s.lower()


def _normalize_field(field: str, value):
    """
    Return a normalised representation suitable for agreement comparison.
    For list fields (iaa_metric_name, iaa_value) returns list[str].
    For everything else returns a single str.
    """
    # --- list fields ---
    if field == "iaa_metric_name":
        raw = value if isinstance(value, list) else ([value] if value else [])
        return [_normalize_iaa_metric(str(m)) for m in raw] or ["not reported"]

    if field == "iaa_value":
        raw = value if isinstance(value, list) else ([value] if value else [])
        return [_normalize_iaa_value(str(v)) for v in raw] or ["na"]

    # --- scalar fields ---
    s = _to_lower(value)

    # "Not reported" / blank -> "No"
    if field in _NOT_REPORTED_AS_NO:
        if s in ("not reported", "nr", "unknown", "-", "", "n/a", "none", "not mentioned"):
            return "no"
        if s in ("yes", "no"):
            return s
        # Anything else that looks truthy → "yes", falsy → "no"
        return s

    # "Not reported" / "No" -> "NA"
    if field in _NOT_REPORTED_AS_NA:
        if s in ("not reported", "no", "nr", "unknown", "-", "", "n/a", "none", "not mentioned"):
            return "na"
        if s == "yes":
            return "yes"
        return "na"

    # expertise_level - collapse to canonical short forms
    if field == "expertise_level":
        v = " ".join(s.split())  # collapse whitespace
        if any(k in v for k in ("expert", "high")):
            return "high (e.g. expert)"
        if any(k in v for k in ("student", "medium")):
            return "medium (e.g. student in the relevant field)"
        if any(k in v for k in ("crowd", "low", "non-expert", "layperson", "lay person")):
            return "low (e.g. crowd)"
        if v in ("na", "n/a", "not applicable"):
            return "na"
        if v in ("not reported", "nr", "unknown", "-", ""):
            return "not reported"
        return v

    # recruitment - normalise platform names
    if field == "recruitment":
        if any(k in s for k in ("mturk", "mechanical turk", "amazon turk")):
            return "amazon turks"
        if s == "amt":
            return "amazon turks"
        if "prolific" in s or "profilic" in s:
            return "profilic"
        if "toloka" in s:
            return "toloka"
        if "yahoo" in s:
            return "yahoo! crowdsourcing"
        if "author" in s:
            return "any authors as annotators"
        if s in ("not reported", "nr", "unknown", "-", ""):
            return "not reported"
        if "crowdsourc" in s:
            if "not" in s:
                return "recruiting not via crowdsourcing platform"
            return "other crowdsourcing platform"
        return s

    # nlp_task_type - normalise to canonical category
    if field == "nlp_task_type":
        if any(k in s for k in ("classif", "label", "tagging", "categor", "binary")):
            return "closed-label classification"
        if any(k in s for k in ("ordinal", "scalar", "rating", "likert", "scale")):
            return "ordinal / scalar rating"
        if any(k in s for k in ("span", "ner", "structur", "sequence label",
                                "coreference", "dependency", "constituency")):
            return "span-level or structural annotation"
        if any(k in s for k in ("compar", "preference", "ranking", "pairwise")):
            return "comparative / preference judgments"
        if any(k in s for k in ("generat", "transform", "open-ended", "open ended",
                                "summar", "paraphras", "translat", "simplif")):
            return "open-ended generation or transformation"
        if s == "other":
            return "other"
        return s

    # language_proficiency
    if field == "language_proficiency":
        if s in ("not reported", "nr", "unknown", "-", ""):
            return "not reported"
        if "non" in s and "native" in s:
            return "non-native"
        if "native" in s:
            return "native"
        if s in ("mixed", "both"):
            return "mixed"
        return s

    # payment_currency
    if field == "payment_currency":
        v = s.upper() if s else ""
        if v in ("NA", "N/A", "NOT APPLICABLE"):
            return "na"
        if v in ("NOT REPORTED", "NR", "UNKNOWN", "-", ""):
            return "not reported"
        return v.lower()

    # compensation - treat "NA" same as "Not reported"
    if field == "compensation":
        if s in ("na", "n/a"):
            return "not reported"
        if s in ("not reported", "nr", "unknown", "-", ""):
            return "not reported"
        # Strip currency symbols for comparison
        cleaned = s.replace("$", "").replace("€", "").replace("£", "").strip()
        return cleaned if cleaned else "not reported"

    # Workload fields - normalize K suffixes, commas
    if field in ("total_annotated_items", "total_annotators",
                 "annotators_per_item", "items_per_annotator"):
        if s in ("not reported", "nr", "unknown", "-", "", "n/a", "none"):
            return "not reported"
        # Normalize commas & K suffix for comparison via _int_tokens fallback
        return s

    return s


def _compare_field(field: str, lv, hv) -> bool:
    """Compare normalised values for one field."""
    ln = _normalize_field(field, lv)
    hn = _normalize_field(field, hv)

    # --- list fields: any-overlap ---
    if isinstance(ln, list) and isinstance(hn, list):
        if set(ln) & set(hn):
            return True
        # fallback: numeric-token overlap (iaa_value)
        if field in _NUMERIC_TOKEN_FIELDS:
            for a in ln:
                for b in hn:
                    ta = _int_tokens(a)
                    tb = _int_tokens(b)
                    if ta and tb and ta & tb:
                        return True
        return False

    # --- scalar exact ---
    if ln == hn:
        return True

    # --- numeric-token fallback for workload / compensation fields ---
    if field in _NUMERIC_TOKEN_FIELDS:
        min_len = 1 if field == "annotators_per_item" else 2
        ta = {t for t in _int_tokens(lv) if len(t) >= min_len}
        tb = {t for t in _int_tokens(hv) if len(t) >= min_len}
        if ta and tb and ta & tb:
            return True

    return False


def calculate_field_agreement(llm_exp: dict, human_exp: dict) -> Dict[str, bool]:
    """Field-level agreement with comprehensive normalization."""
    return {
        field: _compare_field(field, llm_exp.get(field), human_exp.get(field))
        for field in FIELDS
    }


def aggregate_agreement_stats(aligned_results: List[dict]) -> Dict[str, Any]:
    field_matches: Dict[str, int] = defaultdict(int)
    field_totals: Dict[str, int] = defaultdict(int)
    total_pairs = 0

    for result in aligned_results:
        if result.get("skip", False):
            continue
        for slot in result.get("aligned_subtasks", []):
            llm_exp = slot.get("llm")
            human_exp = slot.get("human")
            if llm_exp is None or human_exp is None:
                continue
            total_pairs += 1
            for field, matched in calculate_field_agreement(llm_exp, human_exp).items():
                field_totals[field] += 1
                if matched:
                    field_matches[field] += 1

    stats: Dict[str, Any] = {
        "total_pairs": total_pairs,
        "field_agreement": {},
        "overall_matches": 0,
        "overall_total": 0,
    }
    for field in FIELDS:
        t = field_totals[field]
        m = field_matches[field]
        rate = m / t if t > 0 else 0.0
        stats["field_agreement"][field] = {"matches": m, "total": t, "rate": rate}
        stats["overall_matches"] += m
        stats["overall_total"] += t

    stats["overall_rate"] = (
        stats["overall_matches"] / stats["overall_total"]
        if stats["overall_total"] > 0
        else 0.0
    )
    return stats


# =============================================================================
# BATCH SUBTASK MATCHING
# =============================================================================


def build_matching_batch_requests(
    paper_tasks: List[Dict[str, Any]],
    api: AzureOpenAIApi,
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Build batch-JSONL requests for subtask matching across all papers.

    Args:
        paper_tasks: List of dicts with keys:
            custom_id, llm_subtasks, human_subtasks, paper_content, paper_id
        api: Azure API instance (for model config)

    Returns:
        (requests_list, custom_id_to_index_map)
    """
    requests = []
    id_map: Dict[str, int] = {}

    for idx, task in enumerate(paper_tasks):
        cid = task["custom_id"]
        id_map[cid] = idx

        if task.get("paper_content"):
            prompt = build_subtask_matching_prompt(
                task["paper_content"],
                task["llm_subtasks"],
                task["human_subtasks"],
                task["paper_id"],
            )
        else:
            prompt = build_simple_matching_prompt(
                task["llm_subtasks"],
                task["human_subtasks"],
            )

        req = AzureOpenAIApi.build_batch_line(
            custom_id=cid,
            user_prompt=prompt,
            model=api.model_id,
            temperature=api.temperature,
            top_p=api.top_p,
            max_tokens=1000,
            json_mode=True,
        )
        requests.append(req)

    return requests, id_map


def parse_matching_response(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse the JSON array of matches from a batch result."""
    raw = AzureOpenAIApi.parse_batch_response(result)
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "matches" in parsed:
            parsed = parsed["matches"]
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    return []


def validate_matches(
    matches: List[Dict],
    n_llm: int,
    n_human: int,
) -> List[Dict[str, Any]]:
    """Enforce one-to-one matching and index bounds."""
    valid = []
    used_llm, used_human = set(), set()
    for m in matches:
        if not isinstance(m, dict):
            continue
        li = m.get("llm_idx")
        hi = m.get("human_idx")
        if not isinstance(li, int) or not isinstance(hi, int):
            continue
        if li < 0 or li >= n_llm or hi < 0 or hi >= n_human:
            continue
        if li in used_llm or hi in used_human:
            continue
        used_llm.add(li)
        used_human.add(hi)
        valid.append({"llm_idx": li, "human_idx": hi, "confidence": m.get("confidence", "medium")})
    return valid


# =============================================================================
# CLI
# =============================================================================


def arg_parser():
    p = argparse.ArgumentParser(
        description="LLM-Human Agreement Pipeline (Batch)"
    )
    p.add_argument("--work_dir", required=True, help="Workspace root")
    p.add_argument(
        "--model_id",
        default=None,
        help="Azure deployment / model name for subtask matching (default: AZURE_ENGINE_NAME env var)",
    )
    p.add_argument("--llm_extractions_dir", help="Override LLM extractions dir")
    p.add_argument("--human_csv", help="Override human annotations CSV path")
    p.add_argument("--output_dir", help="Override output dir")
    p.add_argument(
        "--no_llm_matching",
        action="store_true",
        help="Use heuristic matching (no LLM / no batch)",
    )
    p.add_argument(
        "--use_blob",
        action="store_true",
        default=False,
        help="Use Azure Blob Storage for batch I/O",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Temperature for matching LLM calls",
    )
    p.add_argument(
        "--submit_only",
        action="store_true",
        help="Submit the matching batch job and exit without waiting. "
             "Prints the batch_id so you can resume later with --resume.",
    )
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="BATCH_ID",
        help="Resume a previously submitted batch job. "
             "Pass the batch_id printed by --submit_only.",
    )
    return p.parse_args()


# =============================================================================
# MAIN
# =============================================================================


def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)
    name = "Combined"

    # Resolve model name from env if not provided via CLI
    from azure_openai_api import AZURE_ENGINE_NAME
    model_id = args.model_id or AZURE_ENGINE_NAME or "gpt-4.1"

    llm_dir = (
        Path(args.llm_extractions_dir)
        if args.llm_extractions_dir
        else work_dir
        / "Who_Are_Annotators"
        / "Processed_PDFs"
        / f"{name}_Extractions_{model_id}"
    )
    csv_path = (
        Path(args.human_csv)
        if args.human_csv
        else work_dir
        / "Who_Are_Annotators"
        / "Processed_PDFs"
        / f"{name}_CSV_Annotations"
        / "annotations_combined_total.csv"
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else work_dir
        / "Who_Are_Annotators"
        / "Processed_PDFs"
        / f"{name}_Agreement_batch_{model_id}"
    )
    paper_txt_dir = (
        work_dir
        / "Who_Are_Annotators"
        / "Processed_PDFs"
        / f"{name}_Processed"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── resume mode (early exit — no Phase 1 needed) ─────────────────────
    if args.resume:
        batch_id = args.resume
        print(f"\n=== Resuming batch {batch_id} ===")

        api = AzureOpenAIApi(
            model_id=model_id,
            temperature=args.temperature,
        )

        results_path = output_dir / "matching_results.jsonl"
        id_to_result = api.resume_batch(
            batch_id, results_path, use_blob=args.use_blob
        )

        # Reload saved task_meta and paper_tasks
        meta_path = output_dir / "matching_task_meta.json"
        tasks_path = output_dir / "matching_paper_tasks.json"
        if not (meta_path.exists() and tasks_path.exists()):
            print("Warning: task metadata not found, skipping per-result processing")
            print(f"Downloaded {len(id_to_result)} raw results to {output_dir}")
            return

        task_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        paper_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

        print(f"Received {len(id_to_result)} results")

        all_results: List[dict] = []
        stats = {"processed": 0, "skipped": 0, "failed": 0}

        for task, meta in tqdm(
            zip(paper_tasks, task_meta), total=len(paper_tasks), desc="Processing"
        ):
            cid = task["custom_id"]
            result = id_to_result.get(cid)

            if result is None:
                print(f"No batch result for {cid}, using heuristic")
                matches = match_subtasks_heuristic(
                    task["llm_subtasks"], task["human_subtasks"]
                )
            else:
                raw_matches = parse_matching_response(result)
                matches = validate_matches(
                    raw_matches,
                    len(task["llm_subtasks"]),
                    len(task["human_subtasks"]),
                )
                if not matches:
                    matches = match_subtasks_heuristic(
                        task["llm_subtasks"], task["human_subtasks"]
                    )

            aligned_subtasks = create_aligned_results(
                task["llm_subtasks"],
                task["human_subtasks"],
                matches,
                meta["base_id"],
            )
            result_dict = {
                "paper_id": meta["base_id"],
                "skip": False,
                "aligned_subtasks": aligned_subtasks,
                "match_method": "llm" if matches else "heuristic",
                "annotator": meta["annotator"],
            }

            out = output_dir / f"{meta['base_id']}-{meta['annotator']}_agreement.json"
            out.write_text(
                json.dumps(result_dict, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            n_aligned = len(aligned_subtasks)
            print(f"  {meta['base_id']}|{meta['annotator']}: {n_aligned} aligned subtasks")

            all_results.append(result_dict)
            stats["processed"] += 1

        # Jump to Phase 3
        _aggregate_and_print(all_results, stats, output_dir)
        return

    # ── normal flow: Phase 1 + Phase 2 ───────────────────────────────────

    # Load human CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Human CSV not found: {csv_path}")
    print(f"Loading human annotations from: {csv_path}")
    human_df = load_human_csv(csv_path)
    print(f"Loaded {len(human_df)} rows")

    # Get LLM extraction files
    json_files = sorted(llm_dir.glob("*_annotations.json"))
    if not json_files:
        print(f"No extraction files found in: {llm_dir}")
        return
    print(f"Found {len(json_files)} LLM extraction files")

    # ── Phase 1: Prepare matching tasks ──────────────────────────────────
    print("\n=== Phase 1: Preparing matching tasks ===")
    paper_tasks: List[Dict[str, Any]] = []
    task_meta: List[Dict[str, Any]] = []  # parallel metadata for each task

    for json_path in tqdm(json_files, desc="Loading papers"):
        prefix, base_id, annotators = parse_json_filename(json_path)
        llm_json = load_llm_extraction(json_path)
        if llm_json is None or llm_json.get("skip", False):
            continue

        # Paper text for context
        paper_content = None
        txt = paper_txt_dir / f"{prefix}.txt"
        if txt.exists():
            paper_content = txt.read_text(encoding="utf-8", errors="replace")

        if not annotators:
            annotators = ["all"]

        for annotator in annotators:
            human_exps = get_human_experiments_for_paper(
                human_df, base_id, annotator if annotator != "all" else None
            )
            if not human_exps:
                continue

            llm_exps = llm_json.get("experiments", [])
            if not llm_exps:
                continue

            cid = f"match-{base_id}-{annotator}"
            paper_tasks.append(
                {
                    "custom_id": cid,
                    "llm_subtasks": llm_exps,
                    "human_subtasks": human_exps,
                    "paper_content": paper_content,
                    "paper_id": base_id,
                }
            )
            task_meta.append(
                {
                    "custom_id": cid,
                    "base_id": base_id,
                    "annotator": annotator,
                    "llm_json": llm_json,
                    "human_exps": human_exps,
                }
            )

    print(f"Prepared {len(paper_tasks)} matching tasks")

    if not paper_tasks:
        print("No matching tasks to run.")
        return

    # ── Phase 2: Run matching ────────────────────────────────────────────
    all_results: List[dict] = []
    stats = {"processed": 0, "skipped": 0, "failed": 0}

    if args.no_llm_matching:
        # Heuristic matching (no batch job needed)
        print("\n=== Phase 2: Heuristic matching ===")
        for task, meta in tqdm(
            zip(paper_tasks, task_meta), total=len(paper_tasks), desc="Matching"
        ):
            matches = match_subtasks_heuristic(
                task["llm_subtasks"], task["human_subtasks"]
            )
            aligned_subtasks = create_aligned_results(
                task["llm_subtasks"],
                task["human_subtasks"],
                matches,
                meta["base_id"],
            )
            result_dict = {
                "paper_id": meta["base_id"],
                "skip": False,
                "aligned_subtasks": aligned_subtasks,
                "match_method": "heuristic",
                "annotator": meta["annotator"],
            }
            all_results.append(result_dict)
            stats["processed"] += 1
    else:
        # Batch matching via Azure Batch API
        print("\n=== Phase 2: Batch subtask matching ===")
        api = AzureOpenAIApi(
            model_id=model_id,
            temperature=args.temperature,
        )

        requests, _id_map = build_matching_batch_requests(paper_tasks, api)

        # ── submit-only mode ──
        if args.submit_only:
            print(f"Submitting {len(requests)} matching requests as batch (submit only)...")
            # Save task_meta alongside manifest so we can process results later
            meta_path = output_dir / "matching_task_meta.json"
            serialisable_meta = []
            for m in task_meta:
                serialisable_meta.append({
                    "custom_id": m["custom_id"],
                    "base_id": m["base_id"],
                    "annotator": m["annotator"],
                    "llm_json": m["llm_json"],
                    "human_exps": m["human_exps"],
                })
            meta_path.write_text(
                json.dumps(serialisable_meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            serialisable_tasks = []
            for t in paper_tasks:
                serialisable_tasks.append({
                    "custom_id": t["custom_id"],
                    "llm_subtasks": t["llm_subtasks"],
                    "human_subtasks": t["human_subtasks"],
                    "paper_id": t["paper_id"],
                })
            tasks_path = output_dir / "matching_paper_tasks.json"
            tasks_path.write_text(
                json.dumps(serialisable_tasks, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            api.submit_only(
                requests,
                output_dir=output_dir,
                prefix="matching",
                use_blob=args.use_blob,
            )
            print("\nBatch submitted. Run again with --resume <batch_id> to collect results.")
            return

        # ── normal batch: submit + wait ──
        print(f"Submitting {len(requests)} matching requests as batch...")
        id_to_result = api.run_batch(
            requests,
            output_dir=output_dir,
            prefix="matching",
            use_blob=args.use_blob,
        )

        print(f"Received {len(id_to_result)} results")

        # Process each result
        for task, meta in tqdm(
            zip(paper_tasks, task_meta), total=len(paper_tasks), desc="Processing"
        ):
            cid = task["custom_id"]
            result = id_to_result.get(cid)

            if result is None:
                # Fallback to heuristic
                print(f"No batch result for {cid}, using heuristic")
                matches = match_subtasks_heuristic(
                    task["llm_subtasks"], task["human_subtasks"]
                )
            else:
                raw_matches = parse_matching_response(result)
                matches = validate_matches(
                    raw_matches,
                    len(task["llm_subtasks"]),
                    len(task["human_subtasks"]),
                )
                if not matches:
                    matches = match_subtasks_heuristic(
                        task["llm_subtasks"], task["human_subtasks"]
                    )

            aligned_subtasks = create_aligned_results(
                task["llm_subtasks"],
                task["human_subtasks"],
                matches,
                meta["base_id"],
            )
            result_dict = {
                "paper_id": meta["base_id"],
                "skip": False,
                "aligned_subtasks": aligned_subtasks,
                "match_method": "llm" if matches else "heuristic",
                "annotator": meta["annotator"],
            }

            # Save individual result
            out = output_dir / f"{meta['base_id']}-{meta['annotator']}_agreement.json"
            out.write_text(
                json.dumps(result_dict, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            n_aligned = len(aligned_subtasks)
            print(f"  {meta['base_id']}|{meta['annotator']}: {n_aligned} aligned subtasks")

            all_results.append(result_dict)
            stats["processed"] += 1

    # ── Phase 3: Aggregate agreement ─────────────────────────────────────
    _aggregate_and_print(all_results, stats, output_dir)


def _aggregate_and_print(
    all_results: List[dict],
    stats: Dict[str, int],
    output_dir: Path,
) -> None:
    """Phase 3: aggregate agreement stats and print summary."""
    print("\n=== Phase 3: Aggregate agreement ===")
    agreement_stats = aggregate_agreement_stats(all_results)

    stats_path = output_dir / "agreement_summary.json"
    stats_path.write_text(
        json.dumps(agreement_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Terminal summary
    print(f"\n{'=' * 60}")
    print(f"Pipeline Complete")
    print(f"{'=' * 60}")
    print(f"Processed: {stats['processed']}")
    print(f"Failed:    {stats['failed']}")
    print(f"Total aligned pairs: {agreement_stats['total_pairs']}")
    print(f"Overall agreement:   {agreement_stats['overall_rate']:.2%}")
    print(f"Output: {output_dir}")

    print(f"\nPer-Field Agreement:")
    for field, fs in agreement_stats["field_agreement"].items():
        print(f"  {field:45s} {fs['rate']:.2%}  ({fs['matches']}/{fs['total']})")


if __name__ == "__main__":
    main()
