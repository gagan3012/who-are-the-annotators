"""
LLM-Human Agreement Pipeline (v2).
Orchestrates the full pipeline:
1. Load LLM extractions
2. Convert human CSV to JSON (deterministic)
3. Match subtasks (LLM-based or heuristic)
4. Calculate agreement scores

Uses the new modular components instead of the monolithic approach.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import pandas as pd

from openai_api import OpenAIApi
from human_csv_to_json import convert_csv_for_paper
from subtask_matcher import match_paper_extractions
from validation import validate_experiment, FIELDS


# =============================================================================
# FILE PARSING UTILITIES
# =============================================================================

PAPER_PREFIX_RE = re.compile(r"^(?P<base>\d{4}\.[A-Za-z0-9-]+\.[A-Za-z0-9]+)")


def parse_json_filename(json_path: Path) -> Tuple[str, str, List[str]]:
    """
    Parse JSON filename to extract paper ID and annotators.
    
    Example: 2024.acl-long.754-christian-yanran_annotations.json
    -> prefix='2024.acl-long.754-christian-yanran', 
       base_id='2024.acl-long.754', 
       annotators=['christian', 'yanran']
    """
    prefix = json_path.name.replace("_annotations.json", "")
    
    m = PAPER_PREFIX_RE.match(prefix)
    if not m:
        return prefix, prefix, []
    
    base_id = m.group("base")
    rest = prefix[len(base_id):]
    
    if rest.startswith("-"):
        rest = rest[1:]
    
    annotators = [a for a in rest.split("-") if a] if rest else []
    
    return prefix, base_id, annotators


# =============================================================================
# PIPELINE FUNCTIONS
# =============================================================================

def load_llm_extraction(json_path: Path) -> Optional[dict]:
    """Load and validate an LLM extraction JSON file."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        return data
    except Exception as e:
        print(f"Failed to load {json_path.name}: {e}")
        return None


def load_human_csv(csv_path: Path) -> pd.DataFrame:
    """Load the combined human annotations CSV."""
    return pd.read_csv(
        csv_path,
        sep=",",
        engine="python",
        quotechar='"',
        on_bad_lines="warn",
    )


def get_human_experiments_for_paper(
    human_df: pd.DataFrame,
    paper_id: str,
    annotator: Optional[str] = None,
) -> List[dict]:
    """
    Get human annotation experiments for a specific paper/annotator.
    Uses deterministic CSV-to-JSON conversion.
    """
    experiments = convert_csv_for_paper(human_df, paper_id, annotator)
    
    # Ensure all experiments are validated
    return [validate_experiment(exp) for exp in experiments]


def process_single_paper(
    llm_json: dict,
    human_experiments: List[dict],
    paper_content: Optional[str],
    paper_id: str,
    annotator: str,
    api: Optional[OpenAIApi] = None,
    use_llm_matching: bool = True,
) -> dict:
    """
    Process a single paper through the agreement pipeline.
    
    Args:
        llm_json: LLM extraction data
        human_experiments: Human annotation experiments
        paper_content: Paper text for context
        paper_id: Paper identifier
        annotator: Annotator name
        api: OpenAI API for LLM matching
        use_llm_matching: Whether to use LLM for subtask matching
        
    Returns:
        Aligned results dictionary
    """
    # Prepare human JSON in standard format
    human_json = {
        "paper_id": paper_id,
        "skip": False,
        "experiments": human_experiments,
    }
    
    # Match subtasks
    result = match_paper_extractions(
        llm_json,
        human_json,
        paper_content,
        api,
        use_llm=use_llm_matching,
    )
    
    # Add metadata
    result["annotator"] = annotator
    
    return result


# =============================================================================
# AGREEMENT CALCULATION
# =============================================================================

def calculate_field_agreement(llm_exp: dict, human_exp: dict) -> Dict[str, bool]:
    """
    Calculate per-field agreement between LLM and human experiments.
    
    Returns:
        Dictionary mapping field names to match status
    """
    matches = {}
    
    for field in FIELDS:
        llm_val = llm_exp.get(field)
        human_val = human_exp.get(field)
        
        # Handle list fields
        if isinstance(llm_val, list) and isinstance(human_val, list):
            # Check for any overlap
            llm_set = set(str(v).lower().strip() for v in llm_val)
            human_set = set(str(v).lower().strip() for v in human_val)
            matches[field] = len(llm_set & human_set) > 0
        else:
            # String comparison (case-insensitive)
            llm_str = str(llm_val).lower().strip() if llm_val else ""
            human_str = str(human_val).lower().strip() if human_val else ""
            matches[field] = llm_str == human_str
    
    return matches


def aggregate_agreement_stats(aligned_results: List[dict]) -> Dict[str, any]:
    """
    Aggregate agreement statistics across all aligned results.
    
    Returns:
        Statistics dictionary with per-field and overall metrics
    """
    field_matches = defaultdict(int)
    field_totals = defaultdict(int)
    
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
            matches = calculate_field_agreement(llm_exp, human_exp)
            
            for field, matched in matches.items():
                field_totals[field] += 1
                if matched:
                    field_matches[field] += 1
    
    # Calculate agreement rates
    stats = {
        "total_pairs": total_pairs,
        "field_agreement": {},
        "overall_matches": 0,
        "overall_total": 0,
    }
    
    for field in FIELDS:
        total = field_totals[field]
        matches = field_matches[field]
        rate = matches / total if total > 0 else 0.0
        
        stats["field_agreement"][field] = {
            "matches": matches,
            "total": total,
            "rate": rate,
        }
        
        stats["overall_matches"] += matches
        stats["overall_total"] += total
    
    if stats["overall_total"] > 0:
        stats["overall_rate"] = stats["overall_matches"] / stats["overall_total"]
    else:
        stats["overall_rate"] = 0.0
    
    return stats


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def arg_parser():
    parser = argparse.ArgumentParser(
        description="LLM-Human Agreement Pipeline (v2)"
    )
    parser.add_argument(
        "--work_dir",
        required=True,
        help="Workspace directory"
    )
    parser.add_argument(
        "--model_id",
        default="gpt-4.1",
        help="Model ID for subtask matching (default: gpt-4.1)"
    )
    parser.add_argument(
        "--llm_extractions_dir",
        help="Override LLM extractions directory"
    )
    parser.add_argument(
        "--human_csv",
        help="Override human annotations CSV path"
    )
    parser.add_argument(
        "--output_dir",
        help="Override output directory"
    )
    parser.add_argument(
        "--no_llm_matching",
        action="store_true",
        help="Use heuristic matching instead of LLM"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Temperature for LLM matching"
    )
    return parser.parse_args()


def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)
    
    # Set up directories
    name = "Combined"
    
    if args.llm_extractions_dir:
        llm_dir = Path(args.llm_extractions_dir)
    else:
        llm_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Extractions_{args.model_id}"
    
    if args.human_csv:
        csv_path = Path(args.human_csv)
    else:
        csv_path = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_CSV_Annotations" / "annotations_combined_total.csv"
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Agreement_v2_{args.model_id}"
    
    paper_txt_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Processed"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load human CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Human CSV not found: {csv_path}")
    
    print(f"Loading human annotations from: {csv_path}")
    human_df = load_human_csv(csv_path)
    print(f"Loaded {len(human_df)} rows")
    
    # Initialize API for matching
    api = None
    if not args.no_llm_matching:
        print(f"Initializing {args.model_id} for subtask matching...")
        api = OpenAIApi(
            model_id=args.model_id,
            temperature=args.temperature,
        )
    
    # Get LLM extraction files
    json_files = sorted(llm_dir.glob("*_annotations.json"))
    if not json_files:
        print(f"No extraction files found in: {llm_dir}")
        return
    
    print(f"Found {len(json_files)} LLM extraction files")
    
    # Process each file
    all_results = []
    stats = {"processed": 0, "skipped": 0, "failed": 0}
    
    for json_path in json_files:
        prefix, base_id, annotators = parse_json_filename(json_path)
        
        # Load LLM extraction
        llm_json = load_llm_extraction(json_path)
        if llm_json is None:
            stats["failed"] += 1
            continue
        
        # Skip if LLM extraction was skipped
        if llm_json.get("skip", False):
            print(f"Skipping {base_id}: LLM extraction skipped")
            stats["skipped"] += 1
            continue
        
        # Load paper content for context
        paper_content = None
        txt_path = paper_txt_dir / f"{prefix}.txt"
        if txt_path.exists():
            paper_content = txt_path.read_text(encoding="utf-8", errors="replace")
        
        # Process for each annotator
        if not annotators:
            # No specific annotators in filename - process all for this paper
            annotators = ["all"]
        
        for annotator in annotators:
            print(f"\nProcessing: {base_id} | annotator={annotator}")
            
            # Get human experiments
            human_experiments = get_human_experiments_for_paper(
                human_df, base_id, annotator if annotator != "all" else None
            )
            
            if not human_experiments:
                print(f"  No human annotations found")
                continue
            
            # Process
            result = process_single_paper(
                llm_json,
                human_experiments,
                paper_content,
                base_id,
                annotator,
                api,
                use_llm_matching=not args.no_llm_matching,
            )
            
            # Save individual result
            out_path = output_dir / f"{base_id}-{annotator}_agreement.json"
            out_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            
            n_aligned = len(result.get("aligned_subtasks", []))
            print(f"  Aligned {n_aligned} subtasks -> {out_path.name}")
            
            all_results.append(result)
            stats["processed"] += 1
    
    # Calculate aggregate statistics
    print("\n=== Calculating Agreement Statistics ===")
    agreement_stats = aggregate_agreement_stats(all_results)
    
    # Save aggregate stats
    stats_path = output_dir / "agreement_summary.json"
    stats_path.write_text(
        json.dumps(agreement_stats, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    
    # Print summary
    print(f"\n=== Pipeline Complete ===")
    print(f"Processed: {stats['processed']}")
    print(f"Skipped: {stats['skipped']}")
    print(f"Failed: {stats['failed']}")
    print(f"Total aligned pairs: {agreement_stats['total_pairs']}")
    print(f"Overall agreement: {agreement_stats['overall_rate']:.2%}")
    print(f"\nOutput directory: {output_dir}")
    
    # Print per-field agreement
    print("\n=== Per-Field Agreement ===")
    for field, field_stats in agreement_stats["field_agreement"].items():
        rate = field_stats["rate"]
        print(f"  {field}: {rate:.2%} ({field_stats['matches']}/{field_stats['total']})")


if __name__ == "__main__":
    main()
