"""
Prompts Module (v2) — Engineered for high agreement with human annotators.
Modular prompt construction for human annotation extraction.

Prompt-engineering focus:
- Exact canonical output values (Unicode metrics, exact expertise strings, etc.)
- Explicit decision trees for every Yes/No/NA/Not reported field
- Default-value emphasis (e.g. demographics default to "No")
- Common-mistake warnings to prevent LLM over-reporting / hallucination
"""

# =============================================================================
# TAXONOMY SCHEMA — Field Definitions with EXACT allowed values
# =============================================================================

TAXONOMY_SCHEMA = """
## Annotation Taxonomy — EXACT Allowed Values

You MUST output values EXACTLY as listed below — no paraphrasing, no synonyms, no extra words.

### 1. paper_experiment_id
Format: {filename}-1, {filename}-2, etc.

### 2. nlp_task_type — PICK ONE exactly:
  • "Closed-label classification"
  • "Ordinal / scalar rating"
  • "Span-level or structural annotation"
  • "Comparative / preference judgments"
  • "Open-ended generation or transformation"
  • "Other"
Decision rules:
  - Binary / multi-class / multi-label / tagging with fixed schema → "Closed-label classification"
  - Likert scales, 1–5 ratings, quality scores, graded judgments → "Ordinal / scalar rating"
  - NER spans, coreference, constituency/dependency trees, sequence labeling, alignment → "Span-level or structural annotation"
  - A/B choice, ranking, pairwise preference, best–worst scaling → "Comparative / preference judgments"
  - Summarization, paraphrasing, translation, simplification, free-text generation → "Open-ended generation or transformation"
  - Anything that does not fit the above five → "Other"

### 3. subtask_name
Short descriptive name of the annotation subtask. If one experiment covers multiple subtasks, combine them with " | " separator. Keep names concise.

### 4. guidelines_released — "Yes" or "No"
  - "Yes" ONLY IF annotation guidelines are explicitly shared: via URL, appendix, supplementary material, or an explicit statement like "guidelines are available"
  - "No" in ALL other cases — including when the paper merely describes the task instructions in the text
  - DEFAULT: "No"

### 5. iaa_metric_name — LIST of one or more, each EXACTLY one of:
  • "Fleiss' κ"          (use Greek kappa: κ)
  • "Cohen's κ"          (use Greek kappa: κ)
  • "Krippendorff's α"   (use Greek alpha: α)
  • "F1 agreement"
  • "Pearson"
  • "Spearman"
  • "Majority agreement"
  • "Kendall's tau"
  • "Total agreement"     (also called percent agreement, percentage agreement, observed agreement, raw agreement, exact agreement)
  • "Other"               (any metric not in the list above, e.g. ICC, Scott's pi, Gwet's AC1, BLEU)
  • "Not reported"        (no IAA metric mentioned)
IMPORTANT: Use Unicode Greek letters κ and α, NOT "kappa" or "alpha" spelled out.
If a metric is stated but you cannot identify which one, use "Other".
If "None" or no metric is mentioned, use "Not reported".

### 6. iaa_value — LIST aligned 1-to-1 with iaa_metric_name
  - Numeric values as strings (e.g. "0.58", "85.3%", "0.09 to 0.23")
  - "Not reported" if the metric is named but no value given
  - "NA" if the metric itself is "Not reported" or "Other" with no value
  - Keep the same number of elements as iaa_metric_name

### 7–10. Workload fields — integer string or "Not reported"
  - **annotators_per_item**: annotators who labeled EACH item. Integer or "Not reported". Ranges like "2-3" are acceptable.
  - **total_annotators**: total number of distinct annotators. Integer or "Not reported".
  - **total_annotated_items**: total number of items/instances annotated. Integer or "Not reported". If given with K suffix (e.g. "27.9K"), keep as-is (e.g. "27.9K"). If given with commas keep as-is (e.g. "2,864").
  - **items_per_annotator**: how many items each annotator processed. Integer or "Not reported".
  - DEFAULT: "Not reported" — do NOT guess or calculate from other fields.

### 11. recruitment — PICK ONE exactly:
  • "Amazon Turks"                                    (MTurk, AMT, Amazon Mechanical Turk)
  • "Profilic"                                         (note spelling — this is the canonical value even though "Prolific" is the company name)
  • "Toloka"
  • "Yahoo! Crowdsourcing"
  • "Other crowdsourcing platform"                     (any crowdsourcing platform not listed above)
  • "Recruiting not via crowdsourcing platform"        (in-house, lab, university, hired directly, volunteers, internal)
  • "Any authors as annotators"                        (paper authors did the annotation)
  • "Not reported"                                     (recruitment method not stated)
  - If multiple methods: pick the PRIMARY one. If authors AND others, use "Any authors as annotators" only if authors are the main annotators.
  - DEFAULT: "Not reported"

### 12. crowd_qualifications_screening — "Yes", "Not reported", or "NA"
  - "Yes" if any pre-screening, qualification test, or demographic filter is described for crowd workers
  - "Not reported" if crowdsourcing was used but no screening mentioned
  - "NA" if NOT a crowdsourcing platform (recruitment is "Recruiting not via crowdsourcing platform", "Any authors as annotators", or "Not reported")
  - DEFAULT: "NA" when not crowdsourcing; "Not reported" when crowdsourcing

### 13. annotator_training — "Yes", "No", or "NA"
  - "Yes" if training, practice rounds, trial tasks, or detailed instructions WITH feedback are described
  - "No" if no training is described (even if task instructions exist)
  - "NA" if not applicable (e.g. authors annotating their own data)
  - DEFAULT: "No"

### 14. language_proficiency — PICK ONE exactly:
  • "Native"          (native speakers explicitly stated)
  • "Non-native"      (non-native speakers explicitly stated)
  • "Mixed"           (mix of native and non-native, or bilingual)
  • "Not reported"    (proficiency not mentioned)
  - Do NOT infer from dataset language, annotator nationality, or country of residence.
  - DEFAULT: "Not reported"

### 15. expertise_level — PICK ONE exactly:
  • "High (e.g. Expert)"                              (domain experts, professionals, researchers, physicians, linguists explicitly described as experts)
  • "Medium (e.g. Student in the relevant field)"     (students, graduate students, research assistants in the field)
  • "Low (e.g. Crowd)"                                (crowdworkers, lay people, non-experts, general population)
  • "NA"                                               (not applicable)
  • "Not reported"                                     (expertise not mentioned)
  - If a mix, choose the level of the MAJORITY of annotators.
  - DEFAULT: "Not reported"

### 16. payment_currency — PICK ONE exactly:
  • "USD", "EUR", "GBP", "INR", "CNY", "CAD"
  • "Other"            (any other currency, e.g. JPY, AUD, BRL)
  • "NA"               (annotators were not paid / volunteers / authors)
  • "Not reported"     (payment may exist but currency not stated)
  - DEFAULT: "Not reported"
  - If no payment is mentioned at all but recruitment is crowdsourcing, use "Not reported".
  - If explicitly unpaid / volunteer / authors, use "NA".

### 17. compensation — string
  - Hourly rate as number string (e.g. "12", "6.84")
  - Descriptive string if rate is complex (e.g. "$0.60 per HIT", "13.5", "1025")
  - "Not reported" if payment amount not stated
  - "NA" should NOT be used — use "Not reported" instead
  - Keep the paper's own wording/numbers; do NOT convert units.
  - DEFAULT: "Not reported"

### 18–23. Socio-Demographics — ALL are "Yes" or "No" ONLY
  - **age_reported**: "Yes" ONLY if actual age data (mean age, age range, age distribution) is reported WITH values. "No" otherwise.
  - **gender_reported**: "Yes" ONLY if actual gender data (counts, percentages, distribution) is reported WITH values. "No" otherwise.
  - **nation_origin_reported**: "Yes" ONLY if annotators' nationality/country of origin is reported WITH values. "No" otherwise.
  - **nation_residence_reported**: "Yes" ONLY if annotators' country of residence is reported WITH values. "No" otherwise.
  - **education_reported**: "Yes" ONLY if annotators' education level is reported WITH values. "No" otherwise.
  - **political_orientation_reported**: "Yes" ONLY if political orientation is reported WITH values. "No" otherwise.
  *** CRITICAL DEFAULT: "No" for ALL demographic fields. ***
  *** "No" does NOT mean the paper says "we did not collect demographics". ***
  *** "No" simply means the paper does NOT report that specific demographic data. ***
  *** NEVER use "Not reported" for these fields — only "Yes" or "No". ***

### 24. quality_control_filtering — "Yes", "No", or "NA"
  - "Yes" if quality control measures are described (attention checks, gold questions, filtering bad annotators, removing low-quality annotations)
  - "No" if no quality control is described
  - "NA" if experts are trusted without quality control being applicable
  - DEFAULT: "No"

### 25. disagreement_resolution_adjudication — "Yes" or "NA" ONLY
  - "Yes" if majority voting, adjudication, expert resolution, discussion to consensus, or any disagreement resolution method is described
  - "NA" if all labels are kept without resolution, or if resolution is not mentioned
  - *** NEVER output "No" or "Not reported" for this field — ONLY "Yes" or "NA" ***
  - DEFAULT: "NA"
"""


# =============================================================================
# EXTRACTION RULES — Strict decision-making guidance
# =============================================================================

EXTRACTION_RULES = """
## Extraction Rules — READ CAREFULLY

### Experiment Identification
- A DISTINCT experiment = materially different annotation OBJECTIVE or different UNIT of annotation (e.g. sentence-level vs document-level)
- Do NOT split merely for: multiple IAA metrics, multiple datasets, different annotator sub-groups on the same task
- If one task has multiple subtasks (e.g. sentiment + stance), either merge into ONE experiment or split into at most 2–3 separate experiments
- Maximum 3 experiments per paper — if you identify more than 3, output skip=true
- When in doubt, MERGE into fewer experiments

### CRITICAL: Avoid These Common Mistakes
1. **Do NOT use "Not reported" for demographic fields** — use "No". These fields ONLY accept "Yes" or "No".
2. **Do NOT use "No" or "Not reported" for disagreement_resolution_adjudication** — ONLY "Yes" or "NA".
3. **Do NOT spell out "kappa" or "alpha"** in iaa_metric_name — use the Unicode symbols κ and α.
4. **Do NOT infer language proficiency** from the dataset language or annotator country.
5. **Do NOT infer compensation** — report only explicitly stated amounts.
6. **Do NOT assume guidelines are released** just because the paper describes the annotation task.
7. **Do NOT calculate workload fields** from other numbers — only extract explicitly stated values.
8. **When recruitment is "Profilic"** (Prolific), use the exact string "Profilic" — this is the canonical spelling.
9. **For compensation, do NOT use "NA"** — use "Not reported" if amount is not stated.

### Default values summary (when information is absent from the paper):
  - guidelines_released → "No"
  - iaa_metric_name → ["Not reported"]
  - iaa_value → ["Not reported"]
  - workload fields → "Not reported"
  - recruitment → "Not reported"
  - crowd_qualifications_screening → "NA" (non-crowd) or "Not reported" (crowd)
  - annotator_training → "No"
  - language_proficiency → "Not reported"
  - expertise_level → "Not reported"
  - payment_currency → "Not reported"
  - compensation → "Not reported"
  - ALL demographics → "No"
  - quality_control_filtering → "No"
  - disagreement_resolution_adjudication → "NA"
"""


# =============================================================================
# JSON SCHEMA
# =============================================================================

JSON_SCHEMA_TEMPLATE = '''
{{
  "paper_id": "{filename}",
  "skip": false,
  "experiments": [
    {{
      "paper_experiment_id": "{filename}-1",
      "nlp_task_type": "Closed-label classification|Ordinal / scalar rating|Span-level or structural annotation|Comparative / preference judgments|Open-ended generation or transformation|Other",
      "subtask_name": "short descriptive name",
      "guidelines_released": "Yes|No",
      "iaa_metric_name": ["Fleiss' κ|Cohen's κ|Krippendorff's α|F1 agreement|Pearson|Spearman|Majority agreement|Kendall's tau|Total agreement|Other|Not reported"],
      "iaa_value": ["numeric string|Not reported|NA"],
      "annotators_per_item": "integer or range string|Not reported",
      "total_annotators": "integer string|Not reported",
      "total_annotated_items": "integer string|Not reported",
      "items_per_annotator": "integer string|Not reported",
      "recruitment": "Amazon Turks|Profilic|Toloka|Yahoo! Crowdsourcing|Other crowdsourcing platform|Recruiting not via crowdsourcing platform|Any authors as annotators|Not reported",
      "crowd_qualifications_screening": "Yes|Not reported|NA",
      "annotator_training": "Yes|No|NA",
      "language_proficiency": "Native|Non-native|Mixed|Not reported",
      "expertise_level": "High (e.g. Expert)|Medium (e.g. Student in the relevant field)|Low (e.g. Crowd)|NA|Not reported",
      "payment_currency": "USD|EUR|GBP|INR|CNY|CAD|Other|NA|Not reported",
      "compensation": "number or descriptive string|Not reported",
      "age_reported": "Yes|No",
      "gender_reported": "Yes|No",
      "nation_origin_reported": "Yes|No",
      "nation_residence_reported": "Yes|No",
      "education_reported": "Yes|No",
      "political_orientation_reported": "Yes|No",
      "quality_control_filtering": "Yes|No|NA",
      "disagreement_resolution_adjudication": "Yes|NA",
      "evidence": [{{"field": "string", "quote": "exact quote max 50 words", "page": null}}]
    }}
  ]
}}
'''


# =============================================================================
# MAIN EXTRACTION PROMPT
# =============================================================================

def build_extraction_prompt(paper_content: str, filename: str) -> str:
    """
    Build the extraction prompt for a paper.
    
    Args:
        paper_content: Full text content of the paper
        filename: Paper filename/ID
        
    Returns:
        Complete extraction prompt
    """
    json_schema = JSON_SCHEMA_TEMPLATE.format(filename=filename)
    
    return f"""You are extracting structured data about HUMAN ANNOTATION experiments from a scientific paper.
Your task is to fill in a rigid taxonomy. You MUST use ONLY the exact allowed values specified below.
Do NOT paraphrase, do NOT add explanations, do NOT use synonyms.

{TAXONOMY_SCHEMA}

{EXTRACTION_RULES}

## WORKED EXAMPLE

Here is a correctly filled example for a hypothetical paper about hate speech detection using MTurk crowdworkers:

```json
{{
  "paper_id": "example-paper",
  "skip": false,
  "experiments": [
    {{
      "paper_experiment_id": "example-paper-1",
      "nlp_task_type": "Closed-label classification",
      "subtask_name": "hate speech detection",
      "guidelines_released": "No",
      "iaa_metric_name": ["Fleiss' κ"],
      "iaa_value": ["0.62"],
      "annotators_per_item": "3",
      "total_annotators": "50",
      "total_annotated_items": "10000",
      "items_per_annotator": "Not reported",
      "recruitment": "Amazon Turks",
      "crowd_qualifications_screening": "Yes",
      "annotator_training": "No",
      "language_proficiency": "Native",
      "expertise_level": "Low (e.g. Crowd)",
      "payment_currency": "USD",
      "compensation": "12",
      "age_reported": "No",
      "gender_reported": "No",
      "nation_origin_reported": "No",
      "nation_residence_reported": "Yes",
      "education_reported": "No",
      "political_orientation_reported": "No",
      "quality_control_filtering": "Yes",
      "disagreement_resolution_adjudication": "Yes",
      "evidence": [{{"field": "iaa_metric_name", "quote": "We measured inter-annotator agreement using Fleiss' kappa", "page": 4}}]
    }}
  ]
}}
```

## Output Format
Output ONLY valid JSON matching this schema:
{json_schema}

If more than 3 human annotation experiments, output:
{{"paper_id": "{filename}", "skip": true, "reason": "more_than_3_human_annotation_experiments", "experiments": []}}

## Paper Content
{paper_content}

## REMINDER before you write your JSON:
- Demographics (age/gender/nation_origin/nation_residence/education/political_orientation): default is "No", ONLY "Yes" if actual values are reported
- disagreement_resolution_adjudication: ONLY "Yes" or "NA" (NEVER "No" or "Not reported")
- IAA metrics: use Unicode κ and α (NOT "kappa" or "alpha")
- recruitment: use "Profilic" for Prolific (canonical spelling)
- compensation: use "Not reported" (NEVER "NA") when amount is unknown

## Output JSON:
"""


def build_extraction_prompt_compact(paper_content: str, filename: str) -> str:
    """
    Build a more compact extraction prompt (for token-limited models).
    
    Args:
        paper_content: Full text content of the paper  
        filename: Paper filename/ID
        
    Returns:
        Compact extraction prompt
    """
    return f"""Extract human annotation experiments from this paper as JSON.

STRICT RULES:
- Max 3 experiments per paper (skip if more)
- Output ONLY valid JSON, no markdown
- Use EXACT canonical values below — no paraphrasing

EXACT ALLOWED VALUES:
- nlp_task_type: "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other"
- iaa_metric_name (list): "Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"  (USE Unicode κ α)
- recruitment: "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported"
- expertise_level: "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported"
- language_proficiency: "Native" | "Non-native" | "Mixed" | "Not reported"
- guidelines_released / annotator_training: "Yes" | "No" | ("NA" for training only)
- Demographics (age/gender/nation_origin/nation_residence/education/political_orientation)_reported: "Yes" | "No" ONLY (default "No")
- disagreement_resolution_adjudication: "Yes" | "NA" ONLY (NEVER "No" or "Not reported")
- quality_control_filtering: "Yes" | "No" | "NA"
- crowd_qualifications_screening: "Yes" | "Not reported" | "NA"
- compensation: number string or descriptive text or "Not reported" (NEVER "NA")

*** Demographics default to "No". disagreement_resolution defaults to "NA". ***

Paper ID: {filename}

Paper:
{paper_content[:15000]}

Output JSON with paper_id, skip (false), and experiments array:
"""


# =============================================================================
# JSON FIX PROMPT
# =============================================================================

def build_json_fix_prompt(broken_json: str, error_message: str) -> str:
    """
    Build a prompt to fix broken JSON.
    
    Args:
        broken_json: The malformed JSON string
        error_message: The error from json.loads()
        
    Returns:
        JSON fix prompt
    """
    return f"""Fix this JSON so Python's json.loads() can parse it.

ERROR: {error_message}

BROKEN JSON:
{broken_json}

RULES:
- Output ONLY the corrected JSON
- Use double quotes for all keys and strings
- Escape backslashes properly (\\\\times not \\times)
- No trailing commas
- Preserve the original content/meaning

FIXED JSON:
"""


# =============================================================================
# EVIDENCE EXTRACTION PROMPT
# =============================================================================

def build_evidence_extraction_prompt(paper_content: str, field: str, value: str) -> str:
    """
    Build a prompt to extract evidence for a specific field value.
    
    Args:
        paper_content: Full text content of the paper
        field: Field name to find evidence for
        value: Extracted value to verify
        
    Returns:
        Evidence extraction prompt
    """
    return f"""Find the quote in this paper that supports this extraction.

Field: {field}
Extracted value: {value}

Paper content:
{paper_content[:8000]}

Output JSON:
{{"field": "{field}", "quote": "exact quote from paper (max 50 words)", "page": page_number_or_null}}

If no supporting quote found, output:
{{"field": "{field}", "quote": null, "page": null}}

JSON:
"""


# =============================================================================
# VALIDATION PROMPT (for uncertain values)
# =============================================================================

def build_validation_prompt(
    paper_content: str, 
    field: str, 
    extracted_value: str, 
    allowed_values: list
) -> str:
    """
    Build a prompt to validate an extracted value against allowed options.
    
    Args:
        paper_content: Paper text for context
        field: Field being validated
        extracted_value: Current extracted value
        allowed_values: List of allowed values for this field
        
    Returns:
        Validation prompt
    """
    return f"""Given this paper content and extracted value, select the BEST matching option.

Field: {field}
Extracted value: "{extracted_value}"

Allowed options:
{chr(10).join(f'- {v}' for v in allowed_values)}

Paper excerpt (for context):
{paper_content[:3000]}

Output ONLY the best matching option from the allowed list (exact text):
"""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def truncate_paper(paper_content: str, max_tokens: int = 20000) -> str:
    """
    Truncate paper content to approximate token limit.
    Rough estimate: 1 token ≈ 4 characters.
    
    Args:
        paper_content: Full paper text
        max_tokens: Target maximum tokens
        
    Returns:
        Truncated paper content
    """
    max_chars = max_tokens * 4
    if len(paper_content) <= max_chars:
        return paper_content
    
    # Keep beginning and end for context
    half = max_chars // 2
    return paper_content[:half] + "\n\n[... content truncated ...]\n\n" + paper_content[-half:]


def get_system_prompt() -> str:
    """
    Get the system prompt for extraction tasks.
    
    Returns:
        System prompt string
    """
    return """You are an expert at extracting structured information from scientific papers about human annotation experiments.
You follow instructions PRECISELY and output ONLY valid JSON — no markdown fences, no commentary.

Field-level defaults when information is NOT found in the paper:
- guidelines_released → "No"
- annotator_training → "No"
- ALL *_reported demographics fields (age, gender, nation_origin, nation_residence, education, political_orientation) → "No"
- quality_control_filtering → "No"
- disagreement_resolution_adjudication → "NA" (NEVER "No" or "Not reported")
- crowd_qualifications_screening → "NA" (if not crowdsourcing) or "Not reported" (if crowdsourcing)
- recruitment, language_proficiency, expertise_level, payment_currency → "Not reported"
- compensation → "Not reported" (NEVER "NA")
- workload fields (annotators_per_item, total_annotators, total_annotated_items, items_per_annotator) → "Not reported"
- iaa_metric_name → ["Not reported"]
- iaa_value → ["Not reported"]

Use Unicode Greek letters in IAA metrics: κ (kappa) and α (alpha).
Spell Prolific as "Profilic" (canonical taxonomy value).
NEVER invent or calculate values — only extract what the paper explicitly states."""
