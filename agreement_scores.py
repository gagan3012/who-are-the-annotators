import argparse
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

INT_TOKEN_RE = re.compile(r"\d+")
NUM_LIKE_RE = re.compile(r"^\s*-?\d+(\.\d+)?\s*$")

NUMERIC_SUBSTRING_FIELDS = {
    "total_annotated_items",
    "total_annotators",
    "annotators_per_item",
    "items_per_annotator",
    "iaa_value",
    "compensation",
}

ALLOWED_IAA_METRIC = {
    "Fleiss' κ",
    "Cohen's κ",
    "Krippendorff's α",
    "F1 agreement",
    "Pearson",
    "Spearman",
    "Majority agreement",
    "Kendall's tau",
    "Total agreement",
    "Other",
    "Not reported",
}

DEMOGRAPHIC_FIELDS = {
    "age_reported",
    "gender_reported",
    "nation_origin_reported",
    "nation_residence_reported",
    "education_reported",
    "political_orientation_reported",
    "quality_control_filtering",
    "guidelines_released",
    "annotator_training",
}

POST_PROCESSING_FIELDS = {
    "disagreement_resolution_adjudication",
    "crowd_qualifications_screening",
}

COMPENSATION_FIELDS = {
    "compensation",
}

LIST_OVERLAP_FIELDS = {
    "iaa_metric_name", 
    "iaa_value"
}

FIELDS = [
    "nlp_task_type",
    "guidelines_released",
    "iaa_metric_name",
    "iaa_value",
    "annotators_per_item",
    "total_annotators",
    "total_annotated_items",
    "items_per_annotator",
    "recruitment",
    "crowd_qualifications_screening",
    "annotator_training",
    "language_proficiency",
    "expertise_level",
    "payment_currency",
    "compensation",
    "age_reported",
    "gender_reported",
    "nation_origin_reported",
    "nation_residence_reported",
    "education_reported",
    "political_orientation_reported",
    "quality_control_filtering",
    "disagreement_resolution_adjudication",
]

def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", required=True, help="tikz-edit workspace")
    return parser.parse_args()

def normalize_iaa_metric_list(x):
    """
    Normalize iaa_metric_name:
    - Ensure list
    - Strip whitespace
    - If metric not in allowed vocabulary → map to "Other"
    """
    if x is None:
        return []

    if not isinstance(x, list):
        x = [x]

    normalized = []
    for m in x:
        m_str = str(m).strip()

        if m_str in ALLOWED_IAA_METRIC:
            normalized.append(m_str)
        else:
            normalized.append("Other")

    return normalized

def normalize_iaa_value_elem(x) -> str:
    """
    Normalize a single IAA value:
    - Strip percentage sign
    - if numeric-like: round to 2 decimals (half-up), then strip trailing zeros
    - else: return stripped string
    """
    s = str(x).strip()
    # Strip percentage sign
    s_clean = s.rstrip("%").strip()
    if not NUM_LIKE_RE.match(s_clean):
        return s

    try:
        d = Decimal(s_clean)
    except InvalidOperation:
        return s

    d2 = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    # Convert to plain string and strip trailing zeros/dot
    out = format(d2, "f")
    out = out.rstrip("0").rstrip(".")
    return out if out else "0"

# def to_str_list(x):
#     """Convert value to list[str]. Keeps list elements; wraps scalars."""
#     if x is None:
#         return []
#     if isinstance(x, list):
#         return [str(v) for v in x if v is not None]
#     return [str(x)]

# def list_overlap_match(a, b) -> bool:
#     """True if two values share at least one element when treated as lists."""
#     la = set(to_str_list(a))
#     lb = set(to_str_list(b))
#     return len(la.intersection(lb)) > 0

def to_list_for_field(field: str, x):
    """Convert value to list[str], with field-specific normalization."""
    if x is None:
        return []
    if not isinstance(x, list):
        x = [x]

    if field == "iaa_value":
        return [normalize_iaa_value_elem(v) for v in x if v is not None]

    # default: string list
    return [str(v).strip() for v in x if v is not None]

def list_overlap_match(field: str, a, b) -> bool:
    la = set(to_list_for_field(field, a))
    lb = set(to_list_for_field(field, b))
    return len(la.intersection(lb)) > 0

def normalize_expertise(value):
    """
    Normalize expertise_level for comparison:
    - strip whitespace
    - lowercase
    - collapse internal multiple spaces
    """
    if not isinstance(value, str):
        return value

    v = value.strip().lower()
    v = " ".join(v.split())  # collapse multiple spaces
    return v

def normalize_demographic_field(field, value):
    """
    For demographic *_reported fields:
    convert 'Not reported' -> 'No'
    Keep 'Yes' and 'No' unchanged.
    Everything else remains unchanged.
    """
    if field in DEMOGRAPHIC_FIELDS:
        if value == "Not reported":
            return "No"
    return value

def normalize_postprocessing_field(field, value):
    """
    For postprocessing / screening fields:
    convert 'Not reported' -> 'NA'
    Also convert 'No' -> 'NA' for disagreement_resolution_adjudication
    Everything else remains unchanged.
    """
    if field in POST_PROCESSING_FIELDS:
        if value == "Not reported":
            return "NA"
        if field == "disagreement_resolution_adjudication" and value == "No":
            return "NA"
    return value

def normalize_compensation_field(field, value):
    """
    For compensation fields:
    convert 'NA' -> 'Not reported'
    Everything else remains unchanged.
    """
    if field in COMPENSATION_FIELDS:
        if value == "NA":
            return "Not reported"
    return value

# def digit_string(x) -> str:
#     """Return all digits concatenated (no separators)."""
#     if x is None:
#         return ""
#     # If list, join stringified elements (e.g., iaa_value list)
#     if isinstance(x, list):
#         x = " ".join(str(v) for v in x)
#     s = str(x)
#     digits = DIGITS_RE.findall(s)
#     return "".join(digits)

# def numeric_substring_match(a, b) -> bool:
#     """
#     True if the shorter digit string is a substring of the longer.
#     Requires at least 2 digits on both sides to avoid silly matches.
#     """
#     da = digit_string(a)
#     db = digit_string(b)
#     if len(da) < 2 or len(db) < 2:
#         return False
#     short, long_ = (da, db) if len(da) <= len(db) else (db, da)
#     return short in long_

K_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[kK]\b")

def int_tokens(x) -> set[str]:
    """
    Extract integer tokens from a value.
    - Keeps both raw and de-zeroed variants (e.g., '02' -> also '2')
    - Expands K-suffix values (e.g. '27.9K' -> '27900')
    - Strips commas (e.g. '2,864' -> '2864')
    - Works for strings, numbers, lists
    """
    if x is None:
        return set()

    # If list, join elements
    if isinstance(x, list):
        x = " ".join(str(v) for v in x if v is not None)

    s = str(x)
    # Expand K-suffix values
    for m in K_TOKEN_RE.finditer(s):
        try:
            expanded = int(float(m.group(1)) * 1000)
            s += f" {expanded}"
        except (ValueError, OverflowError):
            pass
    # Strip commas
    s = s.replace(",", "")
    toks = INT_TOKEN_RE.findall(s)

    out = set()
    for t in toks:
        out.add(t)
        # also add version without leading zeros, if meaningful
        t2 = t.lstrip("0")
        if t2 == "":
            t2 = "0"
        out.add(t2)
    return out

def numeric_token_overlap_match(a, b, min_token_len: int = 1) -> bool:
    """
    Match if the two values share at least one integer token.
    min_token_len controls how small a token we accept (e.g. 1 allows '2').
    """
    A = {t for t in int_tokens(a) if len(t) >= min_token_len}
    B = {t for t in int_tokens(b) if len(t) >= min_token_len}
    if not A or not B:
        return False
    return len(A.intersection(B)) > 0

def parse_filename(path: Path):
    """
    Example: 2021.acl-long.247-lisa_agreement.json
    -> paper_id='2021.acl-long.247', annotator='lisa'
    """
    name = path.name
    if not name.endswith("_agreement.json"):
        return None, None
    stem = name[:-len("_agreement.json")]  # remove suffix
    parts = stem.split("-")
    if len(parts) < 2:
        return stem, "unknown"
    annotator = parts[-1]
    paper_id = "-".join(parts[:-1])
    return paper_id, annotator

# -------------------------------------------------------------------------
# Extra normalization helpers (used by update_counter)
# -------------------------------------------------------------------------

def _normalize_recruitment(value):
    """Normalise recruitment platform name variants."""
    if not isinstance(value, str):
        return value
    v = value.strip().lower()
    if any(k in v for k in ("mturk", "mechanical turk", "amazon turk")):
        return "Amazon Turks"
    if v == "amt":
        return "Amazon Turks"
    if "prolific" in v or "profilic" in v:
        return "Profilic"
    if "toloka" in v:
        return "Toloka"
    if "yahoo" in v:
        return "Yahoo! Crowdsourcing"
    if "author" in v:
        return "Any authors as annotators"
    if v in ("not reported", "nr", "unknown", "-", ""):
        return "Not reported"
    if "crowdsourc" in v:
        if "not" in v:
            return "Recruiting not via crowdsourcing platform"
        return "Other crowdsourcing platform"
    return value


def _normalize_nlp_task(value):
    """Normalise NLP task type to canonical category."""
    if not isinstance(value, str):
        return value
    v = value.strip().lower()
    if any(k in v for k in ("classif", "label", "tagging", "categor", "binary")):
        return "Closed-label classification"
    if any(k in v for k in ("ordinal", "scalar", "rating", "likert", "scale")):
        return "Ordinal / scalar rating"
    if any(k in v for k in ("span", "ner", "structur", "sequence label",
                            "coreference", "dependency", "constituency")):
        return "Span-level or structural annotation"
    if any(k in v for k in ("compar", "preference", "ranking", "pairwise")):
        return "Comparative / preference judgments"
    if any(k in v for k in ("generat", "transform", "open-ended", "open ended",
                            "summar", "paraphras", "translat", "simplif")):
        return "Open-ended generation or transformation"
    if v == "other":
        return "Other"
    return value


def _normalize_language_proficiency(value):
    """Normalise language proficiency variants."""
    if not isinstance(value, str):
        return value
    v = value.strip().lower()
    if v in ("not reported", "nr", "unknown", "-", ""):
        return "Not reported"
    if "non" in v and "native" in v:
        return "Non-native"
    if "native" in v:
        return "Native"
    if v in ("mixed", "both"):
        return "Mixed"
    return value


def _normalize_payment_currency(value):
    """Normalise payment currency."""
    if not isinstance(value, str):
        return value
    v = value.strip().upper()
    if v in ("NA", "N/A", "NOT APPLICABLE"):
        return "NA"
    if v in ("NOT REPORTED", "NR", "UNKNOWN", "-", ""):
        return "Not reported"
    return v


def _normalize_iaa_value_for_cmp(value):
    """Normalise IAA value(s) for comparison (round to 2 dp)."""
    if value is None:
        return value
    if isinstance(value, list):
        return [normalize_iaa_value_elem(v) for v in value]
    return normalize_iaa_value_elem(value)


def init_counter():
    # per field: matches, total; plus overall
    return {
        "field_matches": defaultdict(int),
        "field_total": defaultdict(int),
        "overall_matches": 0,
        "overall_total": 0,
        "n_tasks": 0,  # number of aligned_subtasks slots actually scored (llm+human present)
        "n_files": 0,  # number of files contributing at least one scored slot
    }

def update_counter(counter, llm_obj, human_obj):
    """
    llm_obj and human_obj are dicts. Do exact matching on values (==).
    """
    counter["n_tasks"] += 1
    for f in FIELDS:
        # if f not in llm_obj or f not in human_obj:
        #     # If missing on one side, count as a comparison? User said skip only for null outputs.
        #     # We'll still compare missing keys as mismatch by treating missing as a unique object.
        #     llm_val = llm_obj.get(f, "__MISSING__")
        #     human_val = human_obj.get(f, "__MISSING__")
        # else:
        #     llm_val = llm_obj[f]
        #     human_val = human_obj[f]
        llm_val = llm_obj.get(f, "__MISSING__")
        human_val = human_obj.get(f, "__MISSING__")

        if f == "iaa_metric_name":
            llm_val = normalize_iaa_metric_list(llm_val)
            human_val = normalize_iaa_metric_list(human_val)

        # Normalize demographic "Not reported" → "No"
        llm_val = normalize_demographic_field(f, llm_val)
        human_val = normalize_demographic_field(f, human_val)

        llm_val = normalize_postprocessing_field(f, llm_val)
        human_val = normalize_postprocessing_field(f, human_val)

        llm_val = normalize_compensation_field(f, llm_val)
        human_val = normalize_compensation_field(f, human_val)

        llm_val = normalize_expertise(llm_val)
        human_val = normalize_expertise(human_val)

        # Recruitment: normalise platform name variants
        if f == "recruitment":
            llm_val = _normalize_recruitment(llm_val)
            human_val = _normalize_recruitment(human_val)

        # NLP task type: normalise category names
        if f == "nlp_task_type":
            llm_val = _normalize_nlp_task(llm_val)
            human_val = _normalize_nlp_task(human_val)

        # Language proficiency
        if f == "language_proficiency":
            llm_val = _normalize_language_proficiency(llm_val)
            human_val = _normalize_language_proficiency(human_val)

        # Payment currency
        if f == "payment_currency":
            llm_val = _normalize_payment_currency(llm_val)
            human_val = _normalize_payment_currency(human_val)

        # IAA values: normalise decimal formatting
        if f == "iaa_value":
            llm_val = _normalize_iaa_value_for_cmp(llm_val)
            human_val = _normalize_iaa_value_for_cmp(human_val)

        counter["field_total"][f] += 1
        counter["overall_total"] += 1

        match = (llm_val == human_val)

        # Numeric-substring fallback for some fields
        if (not match) and (f in LIST_OVERLAP_FIELDS):
            match = list_overlap_match(f, llm_val, human_val)
        # if (not match) and (f in LIST_OVERLAP_FIELDS):
        #     match = list_overlap_match(llm_val, human_val)
        
        if (not match) and (f in NUMERIC_SUBSTRING_FIELDS):
            # allow small tokens for annotators_per_item to catch '2-3' vs '02-Mar'
            if f == "annotators_per_item":
                match = numeric_token_overlap_match(llm_val, human_val, min_token_len=1)
            else:
                # for big-count fields, avoid accidental matches on tiny tokens
                match = numeric_token_overlap_match(llm_val, human_val, min_token_len=2)
        # if (not match) and (f in NUMERIC_SUBSTRING_FIELDS):
        #     match = numeric_substring_match(llm_val, human_val)

        if match:
            counter["field_matches"][f] += 1
            counter["overall_matches"] += 1

def counter_to_row(key_name, key_value, counter):
    row = {
        key_name: key_value,
        "n_files": counter["n_files"],
        "n_tasks": counter["n_tasks"],
        "overall_matches": counter["overall_matches"],
        "overall_total": counter["overall_total"],
        "overall_agreement": (counter["overall_matches"] / counter["overall_total"]) if counter["overall_total"] else 0.0,
    }
    for f in FIELDS:
        m = counter["field_matches"][f]
        t = counter["field_total"][f]
        row[f"{f}__matches"] = m
        row[f"{f}__total"] = t
        row[f"{f}__agreement"] = (m / t) if t else 0.0
    return row

def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)

    name = "Combined"
    data_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Agreement_Analysis"
    out_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_LLM_Human_Agreement_Scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.glob("*_agreement.json"))
    if not files:
        print(f"No *_agreement.json files found in {data_dir}")
        return

    # Aggregators
    by_annotator = defaultdict(init_counter)
    by_paper = defaultdict(init_counter)
    overall = init_counter()

    for path in files:
        paper_id_from_name, annotator = parse_filename(path)
        if paper_id_from_name is None:
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Failed to read JSON {path.name}: {e}")
            continue

        if data.get("skip") is True:
            continue

        paper_id = data.get("paper_id", paper_id_from_name)

        aligned = data.get("aligned_subtasks", [])
        if not isinstance(aligned, list) or not aligned:
            continue

        scored_any_in_file = False

        for slot in aligned:
            if not isinstance(slot, dict):
                continue
            llm_obj = slot.get("llm", None)
            human_obj = slot.get("human", None)

            # User requirement: skip when we cannot match due to null outputs somewhere
            if llm_obj is None or human_obj is None:
                continue
            if not isinstance(llm_obj, dict) or not isinstance(human_obj, dict):
                continue

            scored_any_in_file = True

            update_counter(by_annotator[annotator], llm_obj, human_obj)
            update_counter(by_paper[paper_id], llm_obj, human_obj)
            update_counter(overall, llm_obj, human_obj)

        if scored_any_in_file:
            by_annotator[annotator]["n_files"] += 1
            by_paper[paper_id]["n_files"] += 1
            overall["n_files"] += 1

    # Build dataframes
    annotator_rows = [counter_to_row("annotator", k, v) for k, v in sorted(by_annotator.items(), key=lambda x: x[0])]
    paper_rows = [counter_to_row("paper_id", k, v) for k, v in sorted(by_paper.items(), key=lambda x: x[0])]
    overall_rows = [counter_to_row("scope", "ALL", overall)]

    df_annotator = pd.DataFrame(annotator_rows)
    df_paper = pd.DataFrame(paper_rows)
    df_overall = pd.DataFrame(overall_rows)

    # Save CSVs
    out_annotator = out_dir / "agreement_by_annotator.csv"
    out_paper = out_dir / "agreement_by_paper.csv"
    out_overall = out_dir / "agreement_overall.csv"

    df_annotator.to_csv(out_annotator, index=False)
    df_paper.to_csv(out_paper, index=False)
    df_overall.to_csv(out_overall, index=False)

    print(f"Wrote: {out_annotator}")
    print(f"Wrote: {out_paper}")
    print(f"Wrote: {out_overall}")

    # Quick console summary
    if overall["overall_total"]:
        print(f"Overall agreement: {overall['overall_matches']}/{overall['overall_total']} = {overall['overall_matches']/overall['overall_total']:.4f}")
    else:
        print("No comparable (llm+human) aligned slots found.")

if __name__ == "__main__":
    main()