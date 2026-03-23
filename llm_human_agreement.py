import argparse
import json
import re
import os
import pandas as pd
from pathlib import Path

from prompts import annotator_agreement_prompt, build_json_fix_prompt
from llm_api import Qwen3VLApi, Qwen3_5VLApi

PAPERID_RE = re.compile(r"^\d{4}\.[A-Za-z0-9-]+\.\d+")
PAPER_PREFIX_RE = re.compile(r"^(?P<base>\d{4}\.[A-Za-z0-9-]+\.[A-Za-z0-9]+)")

def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", required=True, help="tikz-edit workspace")
    parser.add_argument("--model_id", required=True, help="Model ID for LLM API (e.g. 'Qwen3-VL-2B-Thinking')")
    parser.add_argument("--temperature", type=float, default=0.2, help="temperature")
    parser.add_argument("--top_p", type=float, default=0.1, help="top_p")
    return parser.parse_args()

def fix_json_with_llm(api, raw, max_tries=3):
    if not raw:
        return ""
    for attempt in range(1, max_tries + 1):
        try:
            json.loads(raw)
            return raw
        except Exception as e:
            if attempt == max_tries:
                return ""
            compiler_log = f"{type(e).__name__}: {e}"
            print(f"JSON parsing failed (attempt {attempt}/{max_tries}): {compiler_log}")
            prompt = build_json_fix_prompt(raw, compiler_log)
            raw = api.request(prompt)
    return ""

def split_json_base_and_annotators(json_path: Path):
    """
    Parse:
      2024.naacl-long.167-subhadeep_annotations.json
      2024.iclr-main.AutomaTikZ-christian-steffen_annotations.json
    into:
      prefix, base_id, annotators[]
    """
    prefix = json_path.name.replace("_annotations.json", "")
    m = PAPER_PREFIX_RE.match(prefix)
    if not m:
        return prefix, prefix, []  # fallback: base_id=prefix, no annos

    base_id = m.group("base")

    rest = prefix[len(base_id):]
    if rest.startswith("-"):
        rest = rest[1:]
    annotators = [a for a in rest.split("-") if a] if rest else []

    return prefix, base_id, annotators


def human_rows_for_paper_and_annotator(human_csv: pd.DataFrame, base_id: str, annotator: str) -> pd.DataFrame:
    """
    Select all rows for one (paper, annotator) from the combined CSV.
    Matching keys:
      - PaperID base: PaperID: task split at ':' (if present)
      - Annotator: Name column (case-insensitive)
    """
    df = human_csv.copy()

    # base paper id (strip any ':task' suffix)
    df["paperid_base"] = df["PaperID: task"].astype(str).str.split(":").str[0].str.strip()

    # normalize annotator name
    df["name_norm"] = df["Name"].astype(str).str.strip().str.lower()

    df = df[(df["paperid_base"] == base_id) & (df["name_norm"] == annotator.strip().lower())].copy()

    # optional stable sort if PaperID: task ends with ':N'
    df["task_index"] = df["PaperID: task"].astype(str).str.split(":").str[-1]
    df["task_index"] = pd.to_numeric(df["task_index"], errors="coerce")
    df = df.sort_values(["task_index"], na_position="last")

    return df


def drop_evidence(obj):
    """Recursively remove any 'evidence' keys from dict/list structures."""
    if isinstance(obj, dict):
        obj = {k: drop_evidence(v) for k, v in obj.items() if k != "evidence"}
        return obj
    if isinstance(obj, list):
        return [drop_evidence(x) for x in obj]
    return obj


def normalize_paperid_task(x: str) -> str:
    """Normalize PaperID: task into a comparable key."""
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = s.replace("\n", " ").strip()
    return s


def extract_base_paperid(paperid_task: str) -> str:
    """
    From '2025.emnlp-main.1797:2' -> '2025.emnlp-main.1797'
    From '2024.acl-long.711' -> '2024.acl-long.711'
    """
    s = normalize_paperid_task(paperid_task)
    return s.split(":")[0].strip()


def base_paperid_from_stem(stem: str) -> str:
    """
    Extract base paper id like '2024.acl-long.754' from
    '2024.acl-long.754-christian' or '2023.acl-long.711-subhadeep-yanran-lisa'
    """
    m = PAPERID_RE.match(stem)
    if not m:
        # fallback: split on '_' or '-' and take first chunk that looks right
        return stem.split("_")[0]
    return m.group(0)

def extract_task_index(paperid_task: str):
    """From 'paper:2' -> 2; else None."""
    s = normalize_paperid_task(paperid_task)
    if ":" in s:
        tail = s.split(":")[-1].strip()
        if tail.isdigit():
            return int(tail)
    return None


def load_llm_json_for_paper(json_dir: Path, paper_stem: str) -> dict:
    matches = sorted(json_dir.glob(f"{paper_stem}*_annotations.json"))
    
    if not matches:
        raise FileNotFoundError(
            f"No LLM JSON found for {paper_stem}. "
            f"Available: {[p.name for p in json_dir.glob(paper_stem+'*')]}"
        )

    return json.loads(matches[0].read_text(encoding="utf-8", errors="replace"))


def get_human_rows_for_paper(human_csv: pd.DataFrame, paper_stem: str) -> pd.DataFrame:
    df = human_csv.copy()

    # Normalize
    df["paperid_task_norm"] = df["PaperID: task"].apply(normalize_paperid_task)
    df["paperid_base"] = df["paperid_task_norm"].apply(extract_base_paperid)
    df["task_index"] = df["paperid_task_norm"].apply(extract_task_index)

    # Filter to this paper
    df_paper = df[df["paperid_base"] == paper_stem].copy()

    # Optional: sort consistently
    df_paper = df_paper.sort_values(["annotator", "task_index"], na_position="last")

    return df_paper


def annotators_from_json_filename(json_path: Path, base_id: str) -> list[str]:
    """
    From '2024.acl-long.754-christian-yanran_annotations.json' -> ['christian','yanran']
    """
    name = json_path.name
    prefix = name.replace("_annotations.json", "")
    # remove leading base id + "-" if present
    rest = prefix[len(base_id):]
    if rest.startswith("-"):
        rest = rest[1:]
    if not rest:
        return []
    return [a for a in rest.split("-") if a]  # annotators are dash-separated


def select_human_rows_for_json(human_csv, base_id: str, annotators: list[str]):
    df = human_csv.copy()
    df["paperid_base"] = df["PaperID: task"].astype(str).str.split(":").str[0].str.strip()
    df = df[df["paperid_base"] == base_id]
    if annotators:
        df = df[df["annotator"].astype(str).str.lower().isin([a.lower() for a in annotators])]
    return df


def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)

    name = "Combined"
    data_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Processed"
    json_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Annotation_Extractions_{args.model_id}"
    csv_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_CSV_Annotations"
    out_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Agreement_Analysis_{args.model_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    max_new_tokens = 10000
    if args.model_id.startswith("Qwen3-VL"):
        model_api = Qwen3VLApi(
            work_dir=args.work_dir,
            model_id=args.model_id,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=max_new_tokens,
        )
    elif args.model_id.startswith("Qwen3.5"):
        model_api = Qwen3_5VLApi(
            work_dir=args.work_dir,
            model_id=args.model_id,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=max_new_tokens,
        )
    else:
        raise ValueError(f"Unsupported model_id: {args.model_id}")
    
    combined_csv_path = csv_dir / "annotations_combined_total.csv"
    if not combined_csv_path.exists():
        raise FileNotFoundError(f"Combined CSV not found: {combined_csv_path}")

    human_csv = pd.read_csv(
        combined_csv_path,
        sep=",",
        engine="python",
        quotechar='"',
        on_bad_lines="warn",
    )
    print("Loaded combined CSV shape:", human_csv.shape)
    print(human_csv.head())

    json_files = sorted(json_dir.glob("*_annotations.json"))

    for json_path in json_files:
        prefix, base_id, annos_in_json = split_json_base_and_annotators(json_path)

        txt_path = data_dir / f"{prefix}.txt"
        if not txt_path.exists():
            print(f"No paper text found for {prefix}. Skipping {json_path.name}")
            continue

        paper_content = txt_path.read_text(encoding="utf-8", errors="replace")

        llm_json = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        llm_json = drop_evidence(llm_json)

        if not annos_in_json:
            print(f"No annotators inferred from JSON filename: {json_path.name}")
            continue

        for annotator in annos_in_json:
            human_rows = human_rows_for_paper_and_annotator(human_csv, base_id, annotator)

            if human_rows.empty:
                print(f"No human CSV rows for {base_id} Name={annotator}.")
                continue

            columns_to_remove = ["Name", "paperid_base", "name_norm", "task_index"]
            human_rows_clean = human_rows.drop(columns=[c for c in columns_to_remove if c in human_rows.columns])
            human_records = human_rows_clean.to_dict(orient="records")

            prompt = annotator_agreement_prompt(paper_content, base_id, llm_json, human_records)
            print(prompt)
            print(
                f"\n=== {base_id} | annotator={annotator} | human_tasks={len(human_records)} | json={json_path.name} ===\n"
            )
            human_json = model_api.request(prompt)
            human_json = fix_json_with_llm(model_api, human_json)
            print(human_json)
            try:
                parsed = json.loads(human_json)
            except json.JSONDecodeError as e:
                print(f"JSON parsing failed for {base_id}-{annotator}: {e}")
                continue

            out_path = out_dir / f"{base_id}-{annotator}_agreement.json"

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)

            print(f"Saved agreement JSON to {out_path}")

if __name__ == "__main__":
    main()