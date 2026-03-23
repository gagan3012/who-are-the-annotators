"""
Subtask Matcher Module.
Uses LLM to match subtasks between LLM and human extractions.
The LLM ONLY selects matching pairs - it does NOT modify any data values.
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any

from openai_api import OpenAIApi


# =============================================================================
# PROMPTS
# =============================================================================

def build_subtask_matching_prompt(
    paper_content: str,
    llm_subtasks: List[dict],
    human_subtasks: List[dict],
    paper_id: str,
) -> str:
    """
    Build a prompt for subtask matching.
    The LLM should ONLY output index pairs - no data modifications.
    
    Args:
        paper_content: Original paper text (for context)
        llm_subtasks: List of LLM-extracted experiments
        human_subtasks: List of human-annotated experiments
        paper_id: Paper identifier
        
    Returns:
        Prompt string
    """
    # Prepare compact summaries for matching
    llm_summary = []
    for i, exp in enumerate(llm_subtasks):
        llm_summary.append({
            "idx": i,
            "subtask_name": exp.get("subtask_name", ""),
            "nlp_task_type": exp.get("nlp_task_type", ""),
            "iaa_metric_name": exp.get("iaa_metric_name", []),
            "total_annotators": exp.get("total_annotators", ""),
        })
    
    human_summary = []
    for i, exp in enumerate(human_subtasks):
        human_summary.append({
            "idx": i,
            "subtask_name": exp.get("subtask_name", ""),
            "nlp_task_type": exp.get("nlp_task_type", ""),
            "iaa_metric_name": exp.get("iaa_metric_name", []),
            "total_annotators": exp.get("total_annotators", ""),
        })
    
    return f"""You are matching annotation subtasks between two extractions of the same research paper.

TASK: Output a JSON array of matched pairs. Each pair indicates which LLM subtask matches which human subtask.

RULES:
1. Only match subtasks that refer to the SAME annotation experiment in the paper.
2. A subtask is identified by: (annotation_question, unit_of_annotation).
3. Use the paper content to resolve ambiguities.
4. If no confident match exists for a subtask, do NOT include it.
5. Each subtask can only be matched ONCE (one-to-one matching).
6. Output ONLY the JSON array - no explanations or other text.

OUTPUT FORMAT:
[
  {{"llm_idx": 0, "human_idx": 0, "confidence": "high"}},
  {{"llm_idx": 1, "human_idx": 2, "confidence": "medium"}}
]

Confidence levels:
- "high": Subtask names clearly refer to the same experiment
- "medium": Subtasks likely refer to the same experiment based on context
- "low": Possible match but uncertain (still include if best available)

Paper ID: {paper_id}

LLM Subtasks (indices 0-based):
{json.dumps(llm_summary, indent=2)}

Human Subtasks (indices 0-based):
{json.dumps(human_summary, indent=2)}

Paper content (first 6000 chars for context):
{paper_content[:6000]}

Output JSON array of matches:"""


def build_simple_matching_prompt(
    llm_subtasks: List[dict],
    human_subtasks: List[dict],
) -> str:
    """
    Build a simpler matching prompt when paper content is not available.
    
    Args:
        llm_subtasks: List of LLM-extracted experiments
        human_subtasks: List of human-annotated experiments
        
    Returns:
        Prompt string
    """
    llm_summary = []
    for i, exp in enumerate(llm_subtasks):
        llm_summary.append({
            "idx": i,
            "subtask_name": exp.get("subtask_name", ""),
            "nlp_task_type": exp.get("nlp_task_type", ""),
        })
    
    human_summary = []
    for i, exp in enumerate(human_subtasks):
        human_summary.append({
            "idx": i,
            "subtask_name": exp.get("subtask_name", ""),
            "nlp_task_type": exp.get("nlp_task_type", ""),
        })
    
    return f"""Match annotation subtasks between LLM and human extractions.

Output a JSON array of matched pairs: [{{"llm_idx": int, "human_idx": int}}]
Only match subtasks referring to the SAME annotation experiment.
Each subtask can only be matched once.

LLM Subtasks:
{json.dumps(llm_summary, indent=2)}

Human Subtasks:
{json.dumps(human_summary, indent=2)}

Output JSON array:"""


# =============================================================================
# MATCHING FUNCTIONS
# =============================================================================

def match_subtasks_with_llm(
    api: OpenAIApi,
    llm_subtasks: List[dict],
    human_subtasks: List[dict],
    paper_content: Optional[str] = None,
    paper_id: str = "",
) -> List[Dict[str, int]]:
    """
    Use LLM to match subtasks between LLM and human extractions.
    
    Args:
        api: OpenAI API client
        llm_subtasks: List of LLM-extracted experiments
        human_subtasks: List of human-annotated experiments
        paper_content: Optional paper text for context
        paper_id: Paper identifier
        
    Returns:
        List of match dictionaries with llm_idx and human_idx
    """
    if not llm_subtasks or not human_subtasks:
        return []
    
    # Build prompt
    if paper_content:
        prompt = build_subtask_matching_prompt(
            paper_content, llm_subtasks, human_subtasks, paper_id
        )
    else:
        prompt = build_simple_matching_prompt(llm_subtasks, human_subtasks)
    
    # Get LLM response
    try:
        response = api.request(prompt, json_mode=True)
        matches = json.loads(response)
        
        # Validate response format
        if not isinstance(matches, list):
            print(f"Warning: LLM returned non-list response: {type(matches)}")
            return []
        
        # Validate each match
        valid_matches = []
        used_llm = set()
        used_human = set()
        
        for match in matches:
            if not isinstance(match, dict):
                continue
            
            llm_idx = match.get("llm_idx")
            human_idx = match.get("human_idx")
            
            # Validate indices
            if not isinstance(llm_idx, int) or not isinstance(human_idx, int):
                continue
            if llm_idx < 0 or llm_idx >= len(llm_subtasks):
                continue
            if human_idx < 0 or human_idx >= len(human_subtasks):
                continue
            
            # Ensure one-to-one matching
            if llm_idx in used_llm or human_idx in used_human:
                continue
            
            used_llm.add(llm_idx)
            used_human.add(human_idx)
            
            valid_matches.append({
                "llm_idx": llm_idx,
                "human_idx": human_idx,
                "confidence": match.get("confidence", "medium"),
            })
        
        return valid_matches
        
    except json.JSONDecodeError as e:
        print(f"Failed to parse LLM response as JSON: {e}")
        return []
    except Exception as e:
        print(f"Error in LLM matching: {e}")
        return []


def match_subtasks_heuristic(
    llm_subtasks: List[dict],
    human_subtasks: List[dict],
) -> List[Dict[str, int]]:
    """
    Heuristic matching as fallback when LLM matching fails or is unavailable.
    Matches by subtask name similarity and task type.
    
    Args:
        llm_subtasks: List of LLM-extracted experiments
        human_subtasks: List of human-annotated experiments
        
    Returns:
        List of match dictionaries
    """
    if not llm_subtasks or not human_subtasks:
        return []
    
    matches = []
    used_human = set()
    
    for llm_idx, llm_exp in enumerate(llm_subtasks):
        llm_name = str(llm_exp.get("subtask_name", "")).lower().strip()
        llm_type = str(llm_exp.get("nlp_task_type", "")).lower().strip()
        
        best_match = None
        best_score = 0
        
        for human_idx, human_exp in enumerate(human_subtasks):
            if human_idx in used_human:
                continue
            
            human_name = str(human_exp.get("subtask_name", "")).lower().strip()
            human_type = str(human_exp.get("nlp_task_type", "")).lower().strip()
            
            # Calculate similarity score
            score = 0
            
            # Exact name match
            if llm_name == human_name:
                score += 10
            # Partial name match
            elif llm_name in human_name or human_name in llm_name:
                score += 5
            # Word overlap
            else:
                llm_words = set(llm_name.split())
                human_words = set(human_name.split())
                overlap = len(llm_words & human_words)
                score += overlap * 2
            
            # Task type match
            if llm_type == human_type:
                score += 3
            elif llm_type and human_type and (llm_type in human_type or human_type in llm_type):
                score += 1
            
            if score > best_score:
                best_score = score
                best_match = human_idx
        
        # Only accept matches with reasonable confidence
        if best_match is not None and best_score >= 3:
            matches.append({
                "llm_idx": llm_idx,
                "human_idx": best_match,
                "confidence": "high" if best_score >= 10 else "medium" if best_score >= 5 else "low",
            })
            used_human.add(best_match)
    
    return matches


def create_aligned_results(
    llm_subtasks: List[dict],
    human_subtasks: List[dict],
    matches: List[Dict[str, int]],
    paper_id: str,
) -> List[dict]:
    """
    Create aligned subtask pairs from matches.
    
    Args:
        llm_subtasks: List of LLM-extracted experiments
        human_subtasks: List of human-annotated experiments
        matches: List of match dictionaries from matching functions
        paper_id: Paper identifier
        
    Returns:
        List of aligned subtask dictionaries
    """
    aligned = []
    
    for i, match in enumerate(matches, 1):
        llm_idx = match["llm_idx"]
        human_idx = match["human_idx"]
        
        llm_exp = llm_subtasks[llm_idx].copy()
        human_exp = human_subtasks[human_idx].copy()
        
        # Update paper_experiment_id for alignment
        new_id = f"{paper_id}-{i}"
        llm_exp["paper_experiment_id"] = new_id
        human_exp["paper_experiment_id"] = new_id
        
        aligned.append({
            "paper_experiment_id": new_id,
            "llm": llm_exp,
            "human": human_exp,
            "match_confidence": match.get("confidence", "unknown"),
        })
    
    return aligned


# =============================================================================
# MAIN MATCHING PIPELINE
# =============================================================================

def match_paper_extractions(
    llm_json: dict,
    human_json: dict,
    paper_content: Optional[str] = None,
    api: Optional[OpenAIApi] = None,
    use_llm: bool = True,
) -> dict:
    """
    Match LLM and human extractions for a single paper.
    
    Args:
        llm_json: LLM extraction JSON (with experiments array)
        human_json: Human extraction JSON (with experiments array)
        paper_content: Optional paper text for context
        api: OpenAI API client (required if use_llm=True)
        use_llm: Whether to use LLM for matching (falls back to heuristic)
        
    Returns:
        Aligned results dictionary
    """
    paper_id = llm_json.get("paper_id", human_json.get("paper_id", "unknown"))
    
    # Handle skip cases
    if llm_json.get("skip", False) or human_json.get("skip", False):
        return {
            "paper_id": paper_id,
            "skip": True,
            "reason": "source_extraction_skipped",
            "aligned_subtasks": [],
        }
    
    llm_subtasks = llm_json.get("experiments", [])
    human_subtasks = human_json.get("experiments", [])
    
    if not llm_subtasks or not human_subtasks:
        return {
            "paper_id": paper_id,
            "skip": True,
            "reason": "no_experiments_to_match",
            "aligned_subtasks": [],
        }
    
    # Perform matching
    if use_llm and api:
        matches = match_subtasks_with_llm(
            api, llm_subtasks, human_subtasks, paper_content, paper_id
        )
        # Fall back to heuristic if LLM matching fails
        if not matches:
            print(f"LLM matching failed for {paper_id}, using heuristic")
            matches = match_subtasks_heuristic(llm_subtasks, human_subtasks)
    else:
        matches = match_subtasks_heuristic(llm_subtasks, human_subtasks)
    
    if not matches:
        return {
            "paper_id": paper_id,
            "skip": True,
            "reason": "no_matches_found",
            "aligned_subtasks": [],
        }
    
    # Create aligned results
    aligned = create_aligned_results(llm_subtasks, human_subtasks, matches, paper_id)
    
    return {
        "paper_id": paper_id,
        "skip": False,
        "aligned_subtasks": aligned,
        "match_method": "llm" if (use_llm and api) else "heuristic",
    }


# =============================================================================
# CLI INTERFACE
# =============================================================================

def arg_parser():
    parser = argparse.ArgumentParser(
        description="Match subtasks between LLM and human extractions"
    )
    parser.add_argument(
        "--llm_json",
        required=True,
        help="Path to LLM extraction JSON file",
    )
    parser.add_argument(
        "--human_json",
        required=True,
        help="Path to human extraction JSON file",
    )
    parser.add_argument(
        "--paper_txt",
        help="Optional: Path to paper text file for context",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output aligned JSON file",
    )
    parser.add_argument(
        "--model_id",
        default="gpt-4.1",
        help="Model ID for matching (default: gpt-4.1)",
    )
    parser.add_argument(
        "--no_llm",
        action="store_true",
        help="Use heuristic matching instead of LLM",
    )
    return parser.parse_args()


def main():
    args = arg_parser()
    
    # Load inputs
    llm_json = json.loads(Path(args.llm_json).read_text(encoding="utf-8"))
    human_json = json.loads(Path(args.human_json).read_text(encoding="utf-8"))
    
    paper_content = None
    if args.paper_txt:
        paper_txt_path = Path(args.paper_txt)
        if paper_txt_path.exists():
            paper_content = paper_txt_path.read_text(encoding="utf-8", errors="replace")
    
    # Initialize API if using LLM
    api = None
    if not args.no_llm:
        api = OpenAIApi(model_id=args.model_id)
    
    # Perform matching
    result = match_paper_extractions(
        llm_json,
        human_json,
        paper_content,
        api,
        use_llm=not args.no_llm,
    )
    
    # Save output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    
    print(f"Matched {len(result.get('aligned_subtasks', []))} subtasks")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
