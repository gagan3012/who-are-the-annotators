"""
Deterministic Human CSV to JSON Converter.
Converts human annotations from CSV format to normalized JSON format
without using LLM, ensuring 100% reproducible conversions.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd

from validation import (
    validate_field,
    validate_experiment,
    FIELDS,
    FIELD_CONFIG,
)


# =============================================================================
# CSV COLUMN TO JSON FIELD MAPPING
# =============================================================================

CSV_TO_JSON_MAP = {
    # Core identifiers
    "PaperID: task": "paper_experiment_id",
    "PaperID": "paper_experiment_id",  # Alternative column name
    
    # General description
    "NLP task": "nlp_task_type",
    "NLP Task": "nlp_task_type",
    "NLP task type": "nlp_task_type",
    "Subtask name": "subtask_name",
    "Subtask": "subtask_name",
    "Task name": "subtask_name",
    "Annotation Guideline released": "guidelines_released",
    "Guidelines released": "guidelines_released",
    "Guidelines": "guidelines_released",
    
    # Agreement
    "IAA Metric Name": "iaa_metric_name",
    "IAA Metric": "iaa_metric_name",
    "Metric": "iaa_metric_name",
    "IAA Value": "iaa_value",
    "IAA": "iaa_value",
    
    # Workload
    "Number of Annotators per item": "annotators_per_item",
    "Annotators per item": "annotators_per_item",
    "Annotators/item": "annotators_per_item",
    "Total number of annotators": "total_annotators",
    "Total annotators": "total_annotators",
    "# Annotators": "total_annotators",
    "Total number of annotated items": "total_annotated_items",
    "Total annotated items": "total_annotated_items",
    "# Items": "total_annotated_items",
    "Number of items per annotator": "items_per_annotator",
    "Items per annotator": "items_per_annotator",
    
    # Recruitment
    "Recruitment": "recruitment",
    "Recruiting": "recruitment",
    "Crowd Qualifications & Screening": "crowd_qualifications_screening",
    "Crowd Qualifications": "crowd_qualifications_screening",
    "Qualifications": "crowd_qualifications_screening",
    "Annotator Training": "annotator_training",
    "Training": "annotator_training",
    "Annotation task language proficency": "language_proficiency",
    "Annotation task language proficiency": "language_proficiency",
    "Language proficiency": "language_proficiency",
    "Language": "language_proficiency",
    "Level of expertise": "expertise_level",
    "Expertise level": "expertise_level",
    "Expertise": "expertise_level",
    
    # Compensation
    "Payment Currency": "payment_currency",
    "Currency": "payment_currency",
    "Compensation": "compensation",
    "Payment": "compensation",
    
    # Demographics
    "Age": "age_reported",
    "Age reported": "age_reported",
    "Gender": "gender_reported",
    "Gender reported": "gender_reported",
    "Nation of origin": "nation_origin_reported",
    "Nationality": "nation_origin_reported",
    "Nation of residence": "nation_residence_reported",
    "Residence": "nation_residence_reported",
    "Education": "education_reported",
    "Education reported": "education_reported",
    "Political orientation": "political_orientation_reported",
    "Political": "political_orientation_reported",
    
    # Post-processing
    "Quality Control & Filtering": "quality_control_filtering",
    "Quality Control": "quality_control_filtering",
    "QC": "quality_control_filtering",
    "Disagreement Resolution / Adjudication": "disagreement_resolution_adjudication",
    "Disagreement Resolution": "disagreement_resolution_adjudication",
    "Adjudication": "disagreement_resolution_adjudication",
}

# Columns to exclude from processing (metadata columns)
EXCLUDE_COLUMNS = {"Name", "Annotator", "name_norm", "paperid_base", "task_index"}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def find_csv_column(df: pd.DataFrame, json_field: str) -> Optional[str]:
    """
    Find the CSV column that maps to a JSON field.
    
    Args:
        df: DataFrame with CSV data
        json_field: Target JSON field name
        
    Returns:
        CSV column name or None
    """
    # Get all possible CSV column names for this JSON field
    possible_names = [k for k, v in CSV_TO_JSON_MAP.items() if v == json_field]
    
    # Check which one exists in the DataFrame
    for name in possible_names:
        if name in df.columns:
            return name
    
    # Try case-insensitive match
    df_cols_lower = {c.lower(): c for c in df.columns}
    for name in possible_names:
        if name.lower() in df_cols_lower:
            return df_cols_lower[name.lower()]
    
    return None


def get_column_value(row: pd.Series, df: pd.DataFrame, json_field: str) -> Any:
    """
    Get the value for a JSON field from a CSV row.
    
    Args:
        row: DataFrame row
        df: Full DataFrame (for column name lookup)
        json_field: Target JSON field name
        
    Returns:
        Raw value from CSV
    """
    csv_col = find_csv_column(df, json_field)
    if csv_col is None:
        return None
    return row.get(csv_col, None)


def extract_paper_id_and_task(paperid_task: str) -> tuple:
    """
    Extract base paper ID and task number from 'PaperID: task' format.
    
    Examples:
        '2024.acl-long.711:1' -> ('2024.acl-long.711', 1)
        '2024.acl-long.711' -> ('2024.acl-long.711', 1)
        
    Returns:
        (base_paper_id, task_number)
    """
    if pd.isna(paperid_task):
        return "", 1
    
    s = str(paperid_task).strip()
    
    if ":" in s:
        parts = s.split(":")
        base_id = parts[0].strip()
        task_str = parts[-1].strip()
        try:
            task_num = int(task_str)
        except ValueError:
            task_num = 1
        return base_id, task_num
    
    return s, 1


def parse_list_value(value: Any, separator: str = "|") -> List[str]:
    """
    Parse a pipe-separated value into a list.
    
    Args:
        value: Raw value (string or already a list)
        separator: Separator character
        
    Returns:
        List of values
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    
    if isinstance(value, list):
        return [str(v).strip() for v in value if v is not None]
    
    s = str(value).strip()
    if not s:
        return []
    
    if separator in s:
        return [v.strip() for v in s.split(separator) if v.strip()]
    
    return [s]


# =============================================================================
# MAIN CONVERSION FUNCTIONS
# =============================================================================

def csv_row_to_json(row: pd.Series, df: pd.DataFrame, paper_id: str, task_idx: int) -> dict:
    """
    Convert a single CSV row to a normalized JSON experiment object.
    
    Args:
        row: DataFrame row
        df: Full DataFrame (for column lookup)
        paper_id: Base paper ID
        task_idx: Task index number
        
    Returns:
        Normalized experiment dictionary
    """
    experiment = {
        "paper_experiment_id": f"{paper_id}-{task_idx}",
    }
    
    # Map each JSON field
    for json_field in FIELDS:
        raw_value = get_column_value(row, df, json_field)
        experiment[json_field] = raw_value
    
    # Get subtask name separately if available
    subtask_col = find_csv_column(df, "subtask_name")
    if subtask_col and subtask_col in row.index:
        experiment["subtask_name"] = row[subtask_col]
    else:
        experiment["subtask_name"] = f"Task {task_idx}"
    
    # Validate and normalize all fields
    validated = validate_experiment(experiment)
    
    return validated


def convert_csv_to_json(csv_path: Path) -> Dict[str, List[dict]]:
    """
    Convert a full CSV file to JSON format, grouped by paper ID.
    
    Args:
        csv_path: Path to CSV file
        
    Returns:
        Dictionary mapping paper_id -> list of experiments
    """
    df = pd.read_csv(
        csv_path,
        sep=",",
        engine="python",
        quotechar='"',
        on_bad_lines="warn",
    )
    
    # Group by paper ID
    papers = {}
    
    for idx, row in df.iterrows():
        # Get paper ID and task number
        paperid_col = find_csv_column(df, "paper_experiment_id")
        if paperid_col:
            paperid_task = row[paperid_col]
        else:
            # Try common column names
            for col in ["PaperID: task", "PaperID", "Paper ID", "paper_id"]:
                if col in df.columns:
                    paperid_task = row[col]
                    break
            else:
                continue
        
        base_id, task_num = extract_paper_id_and_task(paperid_task)
        
        if not base_id:
            continue
        
        # Convert row to JSON
        experiment = csv_row_to_json(row, df, base_id, task_num)
        
        # Group by paper
        if base_id not in papers:
            papers[base_id] = []
        papers[base_id].append(experiment)
    
    return papers


def convert_csv_for_paper(
    df: pd.DataFrame, 
    paper_id: str, 
    annotator: Optional[str] = None
) -> List[dict]:
    """
    Convert CSV rows for a specific paper (and optionally annotator) to JSON.
    
    Args:
        df: DataFrame with CSV data
        paper_id: Base paper ID to filter for
        annotator: Optional annotator name to filter for
        
    Returns:
        List of validated experiment dictionaries
    """
    # Filter for paper
    paperid_col = None
    for col in ["PaperID: task", "PaperID", "Paper ID", "paper_id"]:
        if col in df.columns:
            paperid_col = col
            break
    
    if paperid_col is None:
        return []
    
    # Create paper ID base column
    df_work = df.copy()
    df_work["_paperid_base"] = df_work[paperid_col].astype(str).str.split(":").str[0].str.strip()
    
    # Filter for paper
    mask = df_work["_paperid_base"] == paper_id
    
    # Optionally filter for annotator
    if annotator:
        annotator_col = None
        for col in ["Name", "Annotator", "annotator"]:
            if col in df.columns:
                annotator_col = col
                break
        
        if annotator_col:
            mask &= df_work[annotator_col].astype(str).str.strip().str.lower() == annotator.strip().lower()
    
    df_filtered = df_work[mask].copy()
    
    if df_filtered.empty:
        return []
    
    # Extract task index for sorting
    df_filtered["_task_idx"] = df_filtered[paperid_col].astype(str).str.split(":").str[-1]
    df_filtered["_task_idx"] = pd.to_numeric(df_filtered["_task_idx"], errors="coerce")
    df_filtered = df_filtered.sort_values("_task_idx", na_position="last")
    
    # Convert each row
    experiments = []
    for i, (_, row) in enumerate(df_filtered.iterrows(), 1):
        # Try to get task number from paper ID
        _, task_num = extract_paper_id_and_task(row[paperid_col])
        experiment = csv_row_to_json(row, df, paper_id, task_num if task_num else i)
        experiments.append(experiment)
    
    return experiments


def convert_all_human_annotations(
    csv_path: Path, 
    output_dir: Path
) -> Dict[str, Any]:
    """
    Convert all human annotations from a combined CSV to individual JSON files.
    
    Args:
        csv_path: Path to combined CSV file
        output_dir: Directory to write JSON files
        
    Returns:
        Summary statistics
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load CSV
    df = pd.read_csv(
        csv_path,
        sep=",",
        engine="python",
        quotechar='"',
        on_bad_lines="warn",
    )
    
    print(f"Loaded CSV with {len(df)} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    
    # Group by paper and annotator
    papers_converted = convert_csv_to_json(csv_path)
    
    stats = {
        "total_papers": len(papers_converted),
        "total_experiments": sum(len(exps) for exps in papers_converted.values()),
        "files_written": [],
    }
    
    # Write each paper to a JSON file
    for paper_id, experiments in papers_converted.items():
        output_json = {
            "paper_id": paper_id,
            "skip": False,
            "source": "human_csv",
            "experiments": experiments,
        }
        
        out_file = output_dir / f"{paper_id}_human.json"
        out_file.write_text(json.dumps(output_json, indent=2, ensure_ascii=False), encoding="utf-8")
        stats["files_written"].append(str(out_file))
    
    return stats


# =============================================================================
# CLI INTERFACE
# =============================================================================

def arg_parser():
    parser = argparse.ArgumentParser(
        description="Convert human CSV annotations to normalized JSON format"
    )
    parser.add_argument(
        "--csv_path", 
        required=True, 
        help="Path to combined CSV annotations file"
    )
    parser.add_argument(
        "--output_dir", 
        required=True, 
        help="Directory to write JSON files"
    )
    parser.add_argument(
        "--paper_id",
        help="Optional: Convert only this paper ID"
    )
    parser.add_argument(
        "--annotator",
        help="Optional: Filter for this annotator name"
    )
    return parser.parse_args()


def main():
    args = arg_parser()
    
    csv_path = Path(args.csv_path)
    output_dir = Path(args.output_dir)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    if args.paper_id:
        # Convert single paper
        df = pd.read_csv(csv_path, sep=",", engine="python", quotechar='"', on_bad_lines="warn")
        experiments = convert_csv_for_paper(df, args.paper_id, args.annotator)
        
        output_json = {
            "paper_id": args.paper_id,
            "skip": False,
            "source": "human_csv",
            "experiments": experiments,
        }
        
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"-{args.annotator}" if args.annotator else ""
        out_file = output_dir / f"{args.paper_id}{suffix}_human.json"
        out_file.write_text(json.dumps(output_json, indent=2, ensure_ascii=False), encoding="utf-8")
        
        print(f"Converted {len(experiments)} experiments for {args.paper_id}")
        print(f"Saved to: {out_file}")
    else:
        # Convert all
        stats = convert_all_human_annotations(csv_path, output_dir)
        
        print(f"\n=== Conversion Complete ===")
        print(f"Papers: {stats['total_papers']}")
        print(f"Total experiments: {stats['total_experiments']}")
        print(f"Files written: {len(stats['files_written'])}")


if __name__ == "__main__":
    main()
