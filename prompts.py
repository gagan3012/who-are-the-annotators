def build_json_fix_prompt(broken_json, compiler_log):
    return f"""
You must output ONLY a single valid JSON object. No prose. No markdown. No code fences.
The following JSON failed to parse with Python's json.loads():

COMPILER LOG:
{compiler_log}

BROKEN JSON (verbatim):
{broken_json}

Task: Fix the JSON so that Python's json.loads can parse it.
Rules:
- Escape backslashes in strings properly (e.g. write \\\\times not \\times; \\\\# not \\#).
- Use double quotes for all keys and string values.
- Do not include trailing commas.
- Do not add extra text outside the JSON.
- Preserve the meaning/content.

Output ONLY the corrected JSON object.
"""





# def extract_human_annotations_from_paper_zero_shot(paper_content, filename):
#     return f"""
# Your task is to extract all human annotations for the following scientific paper. Annotate every annotation task reported in the paper
# You need to look at the following things in the paper:

# 1. PaperID task:
# Explanation:
# Annotate every annotation task reported in the paper. 
# Skip papers if there are more than three human annotation experiments.

# Output:
# Text (e.g. {filename}-1, {filename}-2, etc.)

# 2. NLP task:
# Explanation: 
# Closed-label classification = Annotators choose from predefined categories.
# Ordinal / scalar rating = Judgments on a scale.
# Span-level or structural annotation = Annotators mark parts of the input or define structure.
# Comparative / preference judgments = Relative evaluation of two or more items.
# Open-ended generation or transformation = Annotators produce new text or modify input.

# Output:
# Closed-label classification (Binary, multi-class, multi-label, tagging with a fixed schema.)
# Ordinal / scalar rating (Likert scales, 1–5 ratings, graded acceptability, quality scores.)
# Span-level or structural annotation (NER spans, coreference links, constituency/dependency trees, alignment.)
# Comparative / preference judgments (A/B choice, ranking, pairwise preference, best–worst scaling.)
# Open-ended generation or transformation (Summarization, simplification, paraphrasing, translation, explanation writing.)


# 3. Subtask name:
# Explanation:
# Extract the specific name of the annotation subtask.

# Output:
# Text


# 4. Annotation Guideline released: 
# Explanation:
# Yes if the guidelines are reported partially due to space concerns, or are made available through a link, or reference to another publication.

# Output:
# Yes/No


# 5. IAA Metric Name:
# Explanation:
# Multiple selection dropdown. If more than one metric is reported, choose several items in the order of appearance in the paper. Choose Other if they report something else. The corresponding values should be entered in the IAA column in the same order separated by a pipe (|).

# Output:
# Fleiss' κ
# Cohen's κ
# Krippendorff's α
# F1 agreement
# Pearson
# Majority agreement
# Total agreement
# Other
# None


# 6. IAA Value:
# Explanation:
# A numeric field.
# Separate multiple values with a pipe (|).
# Provide NA for any Other metric.

# Output:
# Numeric value(s) or NA


# 7. Number of Annotators per item:
# Explanation:
# A numeric field.
# If the number of annotators per item varies, mean-aggregate. 
# Provide Not reported if not given.

# Output:
# Numeric value or Not reported


# 8. Total number of annotators:
# Explanation:
# A numeric field.
# Provide Not reported if not given.

# Output:
# Numeric value or Not reported


# 9. Total number of annotated items:
# Explanation:
# A numeric field.
# Provide Not reported if not given.

# Output:
# Numeric value or Not reported


# 10. Number of items per annotator:
# Explanation:
# A numeric field.
# Provide Not reported if not given.

# Output:
# Numeric value or Not reported


# 11. Recruitment:
# Explanation:
# How did they hire annotators?

# Output:
# Amazon Turks
# Profilic
# Toloka
# Yahoo! Crowdsourcing
# Other crowdsourcing
# Recruiting not via crowdsourcing
# Any authors as annotators
# Not reported


# 12. Crowd Qualifications & Screening:
# Explanation:
# Applies to crowdsourcers only. 
# Was any annotator pre-selection done before they have seen any tasks?

# Output:
# Yes
# Not reported
# NA


# 13. Annotator Training:
# Explanation:
# Do they report any preliminary training provided to annotators (e.g. calibration sessions, trial studies, hands-on prior experience with the annotation tool).
# No means either Not reported or explicit mention of no training provided.

# Output:
# Yes
# No
# NA


# 14. Annotation task language proficency:
# Explanation:
# Annotation task language proficiency

# Output:
# Native
# Non-native
# Mixed
# Not reported


# 15. Level of expertise:
# Explanation:
# Expertise relevant to the annotation task.
# NA means the task is a general language/knowledge task and does not usually require specialist knowledge.

# Output:
# High (e.g. Expert)
# Medium (e.g. Student in the relevant field)
# Low (e.g. Crowd)
# NA
# Not reported


# 16. Payment Currency:
# Explanation:
# If payment is discussed, which currency they report? 
# Select Other if the reported currency is not on the list. In this case give a string in the Compensation column.
# Not reported means they mention some compensation, but no details given.

# Output:
# USD
# EUR
# GBP
# INR
# CNY
# CAD
# Other


# 17. Compensation:
# Explanation:
# Enter a number if the payment per hour is given.
# If some other payment rate is given enter a string (e.g. 10 yen per 15 items).
# Not reported means payment rate is not discussed.

# Output:
# Numeric value (hourly rate) or Not reported


# 18. Age:
# Explanation:
# Is age reported?

# Output:
# Yes
# No


# 19. Gender:
# Explanation:
# Is gender of annotators reported?

# Output:
# Yes
# No


# 20. Nation of origin:
# Explanation:
# Is nationality of annotators discussed?

# Output:
# Yes
# No


# 21. Nation of residence:
# Explanation:
# Is nation of residence discussed?

# Output:
# Yes
# No


# 22. Education:
# Explanation:
# Is education discussed?

# Output:
# Yes
# No


# 23. Political orientation:
# Explanation:
# Is political orientation discussed?

# Output:
# Yes
# No


# 24. Quality Control & Filtering:
# Explanation:
# Yes means some form of control and post-annotation filtering is reported.
# NA means they employed experts from the beginning, and trusted their judgments. 
# Select Yes, if they report disqualifying experts due to lack of guidelines understanding. 

# Output:
# Yes
# No
# NA


# 25. Disagreement Resolution / Adjudication:
# Explanation:
# Yes = Majority Vote, Soft labels,
# NA means all collected opinions were used. No disagreement resolution was necessary.

# Output:
# Yes
# No
# NA

# Paper Content:
# {paper_content}
# """





# def extract_human_annotations_from_paper_zero_shot(paper_content, filename):
#     return f"""
# You are extracting structured data about HUMAN ANNOTATION experiments described in a scientific paper.

# Hard rules:
# - Output MUST be valid JSON (no markdown, no commentary).
# - Extract EVERY distinct human annotation experiment/task reported in the paper.
# - If there are more than 3 distinct human annotation experiments, output: {{"paper_id":"{filename}","skip":true,"reason":"more_than_3_human_annotation_experiments","experiments":[]}} and STOP.
# - If a field is not reported, use exactly "Not reported" (or "NA" where allowed).
# - For multi-metric fields, use a list in order of appearance.
# - Never invent values; if uncertain, use "Not reported" and add a short note in "evidence".
# - IMPORTANT: Use direct short quotes from the paper as evidence (<= 25 words each) with page number when possible.

# JSON schema:
# {{
#   "paper_id": "{filename}",
#   "skip": false,
#   "experiments": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": "Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Majority agreement" | "Total agreement" | "Other" | "None",
#       "iaa_value": "FLOAT" | "NA",
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing" | "Recruiting not via crowdsourcing" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High" | "Medium" | "Low" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "Not reported",
#       "compensation": "12" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "No" | "NA",
#       "evidence": [
#         {{"field":"total_annotators","quote":"...","page": 7}},
#         {{"field":"iaa_metric_name","quote":"...","page": 8}}
#       ]
#     }}
#   ]
# }}

# Extraction procedure (follow silently):
# 1) Identify all human annotation experiments (look for: annotators, crowdworkers, MTurk, ratings, labeling, IAA, agreement, adjudication, guidelines).
# 2) Create one experiments[] entry per experiment (max 3).
# 3) Fill fields using exact values from the text; otherwise "Not reported"/"NA".
# 4) STOP after producing the JSON.

# Paper content:
# {paper_content}
# """





# def extract_human_annotations_from_paper_zero_shot(paper_content, filename):
#     return f"""
# You are extracting structured data about HUMAN ANNOTATION experiments described in a scientific paper.

# Hard rules:
# - Output MUST be valid JSON (no markdown, no commentary).
# - Extract EVERY distinct human annotation experiment/task reported in the paper.
# - If there are more than 3 distinct human annotation experiments, output: {{"paper_id":"{filename}","skip":true,"reason":"more_than_3_human_annotation_experiments","experiments":[]}} and STOP.
# - If a field is not reported, use exactly "Not reported" (or "NA" where allowed).
# - Never invent values; if uncertain, use "Not reported" and add a short note in "evidence".
# - IMPORTANT: Use direct short quotes from the paper as evidence (<= 25 words each) with page number when possible.
# - Multi-values:
#   - If multiple IAA metrics/values are reported, store them as ARRAYS in the same order of appearance.
#   - If an IAA metric is "Other", the corresponding value must be "NA" in iaa_value at the same index.

# Definitions (use these exact categories):
# - NLP task types:
#   - Closed-label classification = Annotators choose from predefined categories (binary, multi-class, multi-label, tagging with a fixed schema).
#   - Ordinal / scalar rating = Judgments on a scale (Likert, 1–5 ratings, graded acceptability, quality scores).
#   - Span-level or structural annotation = Annotators mark parts of the input or define structure (NER spans, coreference links, constituency/dependency trees, alignment).
#   - Comparative / preference judgments = Relative evaluation of two or more items (A/B choice, ranking, pairwise preference, best–worst scaling).
#   - Open-ended generation or transformation = Annotators produce new text or modify input (summarization, simplification, paraphrasing, translation, explanation writing).

# Field instructions (carry-over from original guidelines):
# - PaperID task:
#   - Annotate every annotation task reported in the paper.
#   - Paper experiment IDs must be "{filename}-1", "{filename}-2", "{filename}-3" as needed.
# - IAA Metric Name:
#   - Choose one or more (order of appearance). If none is reported, use ["None"].
# - IAA Value:
#   - Numeric field(s). If multiple values, provide multiple entries in the array in the same order as iaa_metric_name.
#   - If metric is Other, value must be "NA".
# - Number of annotators per item:
#   - If varies, mean-aggregate (report the mean as a string/number). If not given: "Not reported".
# - Recruitment:
#   - Select the best match from the allowed list; if unclear: "Not reported".
# - Crowd Qualifications & Screening:
#   - Applies to crowdsourcing only. If not crowdsourcing: "NA". If crowdsourcing but not reported: "Not reported".
# - Annotator Training:
#   - Yes only if training is described; otherwise No. If not applicable: "NA".
# - Quality Control & Filtering:
#   - Yes means some form of control and post-annotation filtering is reported.
#   - NA means they employed experts from the beginning and trusted judgments.
#   - Select Yes if they disqualify experts due to guideline misunderstanding.
# - Disagreement Resolution / Adjudication:
#   - Yes = Majority vote / soft labels / adjudication.
#   - NA means all collected opinions were used (no resolution needed).

# JSON schema (output must match exactly; types are strings unless noted):
# {{
#   "paper_id": "{filename}",
#   "skip": false,
#   "experiments": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Majority agreement" | "Total agreement" | "Other" | "None"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing" | "Recruiting not via crowdsourcing" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High" | "Medium" | "Low" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "No" | "NA",
#       "evidence": [
#         {{"field":"total_annotators","quote":"...","page": 7}},
#         {{"field":"iaa_metric_name","quote":"...","page": 8}}
#       ]
#     }}
#   ]
# }}

# Extraction procedure (follow silently):
# 1) Identify all human annotation experiments (look for: annotators, crowdworkers, MTurk, ratings, labeling, IAA, agreement, adjudication, guidelines).
# 2) Create one experiments[] entry per experiment (max 3).
# 3) Fill fields using exact values from the text; otherwise "Not reported"/"NA".
# 4) STOP after producing the JSON.

# Paper content:
# {paper_content}
# """





# def extract_human_annotations_from_paper_zero_shot(paper_content, filename):
#     return f"""
# You are extracting structured data about HUMAN ANNOTATION experiments described in a scientific paper.

# Hard rules:
# - Output MUST be valid JSON (no markdown, no commentary).
# - Extract EVERY distinct human annotation experiment/task reported in the paper.
# - If there are more than 3 distinct human annotation experiments, output: {{"paper_id":"{filename}","skip":true,"reason":"more_than_3_human_annotation_experiments","experiments":[]}} and STOP.
# - If a field is not reported, use exactly "Not reported" (or "NA" where allowed).
# - Never invent values; if uncertain, use "Not reported" and add a short note in "evidence".
# - IMPORTANT: Use direct short quotes from the paper as evidence (<= 25 words each) with page number when possible.
# - Multi-values:
#   - If multiple IAA metrics/values are reported, store them as ARRAYS in the same order of appearance.
#   - If an IAA metric is "Other", the corresponding value must be "NA" in iaa_value at the same index.

# Field instructions (carry-over from original guidelines):
# General Description:
#   - PaperID task:
#     - The annotation instance is a paper. A paper can report multiple annotation studies.
#     - Annotate every annotation task reported in the paper, entering the same paper ID each time.
#     - Skip papers that contain more than three human annotation experiments.
#     - Paper experiment IDs must be "{filename}-1", "{filename}-2", "{filename}-3" as needed.
#   - NLP task:
#     - Closed-label classification = Annotators choose from predefined categories (binary, multi-class, multi-label, tagging with a fixed schema).
#     - Ordinal / scalar rating = Judgments on a scale (Likert, 1–5 ratings, graded acceptability, quality scores).
#     - Span-level or structural annotation = Annotators mark parts of the input or define structure (NER spans, coreference links, constituency/dependency trees, alignment).
#     - Comparative / preference judgments = Relative evaluation of two or more items (A/B choice, ranking, pairwise preference, best–worst scaling).
#     - Open-ended generation or transformation = Annotators produce new text or modify input (summarization, simplification, paraphrasing, translation, explanation writing).
#   - Subtask name:
#     - Extract the specific name of the annotation subtask to be able to match the order of annotation subtasks reported in one paper.
#   - Annotation Guideline released:
#     - "Yes" means the guidelines are reported to a large extent (if full coverage was impossible due to space limitations), or are made available through a link, or reference to another publication.
#     - "No" means guidelines are not reported as available.
# Agreement Level:
#   - IAA Metric Name:
#     - Choose one or more (order of appearance). If none is reported, use ["None"].
#   - IAA Value:
#     - Numeric field(s). If multiple values, provide multiple entries in the array in the same order as iaa_metric_name.
#     - If metric is Other, value must be "NA".
# Workload:
#   - Number of annotators per item:
#     - A numeric/string field. Enter "Not reported" if this information is not given. 
#     - If the number of annotators per item varies, mean-aggregate. 
#     - "Not reported" means this information is not given.
#   - Total number of annotators:
#     - A numeric/string field. Enter "Not reported" if this information is not given.
#   - Total number of annotated items:
#     - A numeric/string field.mEnter "Not reported" if this information is not given.
#   - Number of items per annotator:
#     - A numeric/string field. Enter "Not reported" if this information is not given.
# Recruitment and Requirements to Annotator Qualifications:
#   - Recruitment:
#     - How did they hire annotators? Select one of the option on the list. 
#     - "Not reported" means the paper does not specify the details of the recruitment process. 
#   - Crowd Qualifications & Screening:
#     - Applies to crowdsourcers only. 
#     - Was any annotator pre-selection done before they have seen any tasks?
#     - "Yes" means the author report some preliminary selection criteria.
#     - "Not reported" means no quality-related pre-selection criteria for crowdsourcers are given in the paper, additional to socio-demographics.
#     - "NA" is no crowdsourcers employed.
#   - Annotator training:
#     - Do they report any preliminary training provided to annotators (e.g. calibration sessions, trial studies, hands-on prior experience with the annotation tool).
#     - "Yes" means some form of annotator training is reported.
#     - "No" means either Not reported or explicit mention of no training provided.
#     - "NA" means they have a relatively straightforward task and unambiguous guidelines, or there is a good reason to believe that the annotators are well-familiar with the task (e.g. co-authors, previous experience).
#   - Annotation task language proficiency:
#     - "Native" means the authors report that they employed the annotators who are native speakers of the annotated data.
#     - "Mixed" means they employed both native and non-native speakers.
#     - "Non-native" means the authors report some level of proficiency in the language of the annotated data.
#   - Level of expertise:
#     - Expertise relevant to the annotation task.
#     - "NA" means the task is a general language/knowledge task and does not usually require specialist knowledge.
#     - "Not reported" means the payment currency is not given in the paper.
# Compensation:
#   - Payment Currency:
#     - If payment is discussed, which currency they report? Select one of the currency abbreviation from the list.
#     - Select "Other" if the reported currency is not on the list. In this case give a string in the Compensation column.
#     - "NA" means that the annotation was not paid (e.g. co-authors, voluntary effort, students withing their training programs).
#     - "Not reported" means either compensation is not mentioned or they mention some compensation, but no specific details are given.
#   - Compensation:
#     - A numeric/string field.
#     - Enter a number if the payment per hour is given.
#     - If some other payment rate is given enter a string (e.g. 10 yen per 15 items).
#     - Enter "Not reported" if the payment rate is not discussed.
# Socio-Demographic Parameters:
#   - Age:
#     - Is age reported?
#   - Gender:
#     - Is gender of annotators reported?
#   - Nation of origin:
#     - Is nationality of annotators discussed? This is interpreted as the country of birth.
#   - Nation of residence:
#     - Is nation of residence at the time of annotation discussed? It can be different from the nation of origin.
#   - Education:
#     - Is education discussed?
#   - Political orientation:
#     - Is political orientation discussed?
# Post-Processing Annotations:
#   - Quality Control & Filtering:
#     - Yes means some form of control and post-annotation filtering is reported.
#     - "No" means nothing is reported about filtering the annotation results, where non-experts are involved.
#     - "NA" means they employed experts from the beginning, and trusted their judgments. 
#     - Select Yes, if they report disqualifying experts due to lack of guidelines understanding. 
#   - Disagreement Resolution / Adjudication:
#     - "Yes" means some method of disagreement resolution is reported (e.g. Majority Vote, Soft labels, third (external) judge).
#     - "NA" means all opinions were used (possibly after filtering the responses of disqualified annotators). No disagreement resolution was necessary.

# JSON schema (output must match exactly; types are strings unless noted):
# {{
#   "paper_id": "{filename}",
#   "skip": false,
#   "experiments": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | Other,
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | Spearman | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "NA",
#       "evidence": [
#         {{"field":"total_annotators","quote":"...","page": 7}},
#         {{"field":"iaa_metric_name","quote":"...","page": 8}}
#       ]
#     }}
#   ]
# }}

# Extraction procedure (follow silently):
# 1) Identify all human annotation experiments (look for: annotators, crowdworkers, MTurk, ratings, labeling, IAA, agreement, adjudication, guidelines).
# 2) Create one experiments[] entry per experiment (max 3).
# 3) Fill fields using exact values from the text; otherwise "Not reported"/"NA".
# 4) STOP after producing the JSON.

# Paper content:
# {paper_content}
# """




def extract_human_annotations_from_paper_zero_shot(paper_content, filename):
    return f"""
You are extracting structured data about HUMAN ANNOTATION experiments described in a scientific paper.

Hard rules:
- Output MUST be valid JSON (no markdown, no commentary).
- Identify ALL distinct human annotation experiments reported in the paper (maximum 3).
- A distinct experiment = a distinct annotation setup defined by:
  (a) a different annotation objective/question OR
  (b) a different unit of annotation (e.g., span vs document vs pairwise comparison).
- Do NOT split experiments merely because:
  - multiple metrics are reported,
  - multiple datasets/language pairs are used under the same setup,
  - multiple annotator groups evaluate the same task.
- If more than 3 distinct human annotation experiments are clearly described, output:
  {{"paper_id":"{filename}","skip":true,"reason":"more_than_3_human_annotation_experiments","experiments":[]}} and STOP.
- Create exactly one experiments[] entry per distinct experiment (max 3).

Field instructions (carry-over from original guidelines):
General Description:
  - PaperID task (paper_experiment_id):
    - The annotation instance is a paper. A paper can report multiple annotation studies.
    - Annotate every annotation task reported in the paper, entering the same paper ID each time.
    - Skip papers that contain more than three human annotation experiments.
    - Paper experiment IDs must be "{filename}-1", "{filename}-2", "{filename}-3" as needed.
  - NLP task (nlp_task_type):
    - Closed-label classification = Annotators choose from predefined categories (binary, multi-class, multi-label, tagging with a fixed schema).
    - Ordinal / scalar rating = Judgments on a scale (Likert, 1–5 ratings, graded acceptability, quality scores).
    - Span-level or structural annotation = Annotators mark parts of the input or define structure (NER spans, coreference links, constituency/dependency trees, alignment).
    - Comparative / preference judgments = Relative evaluation of two or more items (A/B choice, ranking, pairwise preference, best–worst scaling).
    - Open-ended generation or transformation = Annotators produce new text or modify input (summarization, simplification, paraphrasing, translation, explanation writing).
  - Subtask name (subtask_name):
    - Extract the specific name of the annotation subtask to be able to match the order of annotation subtasks reported in one paper.
  - Annotation Guideline released (guidelines_released):
    - Output "Yes" ONLY if the paper explicitly indicates that annotation guidelines/instructions exist AND are accessible, e.g.:
      (a) a URL / appendix / supplementary / link / manual / repository for guidelines,
      (b) "we follow the guidelines of [dataset/prior work]" OR "we used the annotation manual from [X]",
      (c) "the full guidelines are provided in Appendix/Supplementary/online",
      (d) the paper includes a concrete guideline section with multiple explicit rules/examples ("Annotators were instructed to…", label definitions, decision rules).
    - Output "No" if the paper merely describes the task at a high level (e.g., "annotators labeled X") without providing accessible instructions/rules or pointing to a manual.
    - Do NOT infer "Yes" from quality control, IAA, training, or "we recruited/trained annotators".
Agreement Level:
  - IAA Metric Name (iaa_metric_name):
    - Extract ALL inter-annotator agreement (IAA) / agreement / reliability metrics explicitly reported for this experiment.
    - Store as an ARRAY in the same order they appear in the paper.
    - Allowed values are exactly: ["Fleiss' κ","Cohen's κ","Krippendorff's α","F1 agreement","Pearson","Spearman","Majority agreement","Kendall's tau","Total agreement","Other","Not reported"].
    - If the paper reports a metric that is not exactly one of the allowed values (e.g., "Spearman’s ρ", "Kendall Tau-b", "Scott’s Pi", "Spearman rho"), map that metric name to "Other" (do NOT invent a closer label).
    - If the paper reports no IAA metric/value for this experiment, set iaa_metric_name = ["Not reported"].
    - Do NOT infer IAA from statements like "we ensured quality" or "annotators agreed"; only record metrics with an explicit name/value.
  - IAA Value (iaa_value):
    - Store as an ARRAY aligned by index with iaa_metric_name.
    - If iaa_metric_name[i] == "Other", then iaa_value[i] MUST be "NA".
    - Otherwise, iaa_value[i] must be:
      - a numeric string for a single reported value (e.g., "0.62"), OR
      - a string if the paper reports a range/interval or non-single-number format (e.g., "0.40–0.55", "between 0.3 and 0.5").
    - If iaa_metric_name == ["Not reported"], then iaa_value MUST be ["Not reported"].
Workload:
  - Number of annotators per item (annotators_per_item):
    - A numeric/string field.
    - If the number of annotators per item varies, mean-aggregate.
    - Enter "Not reported" if this information is not given.
  - Total number of annotators (total_annotators):
    - A numeric/string field.
    - Enter "Not reported" if this information is not given.
  - Total number of annotated items (total_annotated_items):
    - A numeric/string field.
    - Enter "Not reported" if this information is not given.
  - Number of items per annotator (items_per_annotator):
    - A numeric/string field.
    - Enter "Not reported" if this information is not given.
Recruitment and Requirements to Annotator Qualifications:
  - Recruitment (recruitment):
    - Select one of the allowed options.
    - Choose a specific crowdsourcing platform (Amazon Turks, Profilic, Toloka, Yahoo! Crowdsourcing) ONLY if explicitly named.
    - Choose "Other crowdsourcing platform" ONLY if the paper explicitly mentions crowdsourcing but not one of the listed platforms.
    - Choose "Any authors as annotators" ONLY if authors/co-authors are explicitly the annotators.
    - Choose "Recruiting not via crowdsourcing platform" ONLY if the paper explicitly states annotators were hired internally (e.g., lab members, research assistants, company employees, students recruited by the authors).
    - If the paper merely states "we recruited annotators" without specifying how or through what channel, output "Not reported".
  - Crowd Qualifications & Screening (crowd_qualifications_screening):
    - Applies ONLY if recruitment involves a crowdsourcing platform.
    - If no crowdsourcing platform is used → output "NA".
    - If crowdsourcing is used AND the paper explicitly reports pre-selection criteria (e.g., qualification tests, approval rate thresholds, screening tasks) → output "Yes".
    - If crowdsourcing is used but no screening/pre-selection criteria are mentioned → output "Not reported".
  - Annotator training (annotator_training):
    - Output "Yes" ONLY if the paper explicitly reports training activities (e.g., calibration sessions, pilot phase, practice rounds, instruction sessions, training materials).
    - Output "No" if the paper explicitly states no training was provided OR if training is not mentioned at all.
    - Output "NA" ONLY if annotators are explicitly stated to be authors/co-authors or domain experts whose prior expertise clearly replaces the need for training.
  - Annotation task language proficiency (language_proficiency):
    - Output "Native", "Non-native", or "Mixed" ONLY if the paper explicitly reports annotators' native-speaker status or language proficiency requirements/tests.
    - Mentions of nationality, ethnicity, country of residence, or recruitment location are NOT sufficient evidence of language proficiency.
    - If the paper does not explicitly state native/non-native status or a language proficiency requirement, output "Not reported".
    - Do NOT infer language proficiency from the dataset language (e.g., English dataset does NOT imply native speakers).
  - Level of expertise (expertise_level):
    - This field describes the annotators’ relevant expertise for the annotation task.
    - Output "High (e.g. Expert)" ONLY if the paper explicitly states annotators are (domain) experts/professionals (e.g., clinicians, lawyers, linguists hired as experts) or gives clear expert credentials relevant to the task.
    - Output "Medium (e.g. Student in the relevant field)" ONLY if the paper explicitly states annotators are students/grad students/research assistants in a relevant field (or comparable "trained annotators") AND this is tied to the task domain.
    - Output "Low (e.g. Crowd)" ONLY if the paper explicitly states annotators are crowdworkers or recruited via a crowdsourcing platform (e.g., MTurk/Prolific/Toloka/Yahoo crowdsourcing).
    - Output "NA" if the task does not require specialist knowledge AND the paper does not explicitly describe annotators as experts/students/crowdworkers (i.e., general-purpose language judgments with no stated expertise).
    - Output "Not reported" ONLY if the paper discusses expertise/qualifications but does not specify the level (e.g., "qualified annotators" with no details).
Compensation:
  - Payment Currency (payment_currency):
    - Output one of: "USD", "EUR", "GBP", "INR", "CNY", "CAD", "Other", "NA", "Not reported".
    - Output a currency ONLY if the paper explicitly states the currency (e.g., "$15/hour", "€10 per task", "paid in USD").
    - Output "Other" ONLY if a currency is explicitly stated but not in the predefined list.
    - Output "NA" ONLY if the paper explicitly states that annotation was unpaid (e.g., voluntary effort, co-authors, unpaid students).
    - Output "Not reported" if:
      - Compensation is not mentioned at all, OR
      - Payment is mentioned but no currency is explicitly stated.
    - Do NOT infer currency from recruitment platform, country, or institution.
  - Compensation (compensation):
    - Enter a numeric string ONLY if a specific hourly rate is explicitly stated (e.g., "12").
    - If a non-hourly rate is explicitly stated, enter the exact string (e.g., "10 yen per 15 items").
    - Output "NA" ONLY if the paper explicitly states the work was unpaid.
    - Output "Not reported" if:
      - No payment amount is given, OR
      - Payment is mentioned but no rate is specified.
    - Do NOT assume that employment implies payment unless explicitly stated.
Socio-Demographic Parameters:
  - Age (age_reported):
    - "Yes" only if age ranges, mean age, age groups, or explicit age descriptions are reported.
    - Otherwise output "No".
  - Gender (gender_reported):
    - "Yes" only if gender distribution or explicit gender information is reported (e.g., "60% female", "3 male annotators").
    - Otherwise output "No".
  - Nation of origin (nation_origin_reported):
    - "Yes" only if country of birth or nationality is explicitly described.
    - Otherwise output "No".
  - Nation of residence (nation_residence_reported):
    - "Yes" only if the country of residence at the time of annotation is explicitly stated.
    - Otherwise output "No".
  - Education (education_reported):
    "Yes" only if education level or academic background is explicitly described (e.g., "undergraduate students", "some college degree", "PhD holders").
    - Otherwise output "No".
  - Political orientation (political_orientation_reported):
    - "Yes" only if political orientation or ideology of annotators is explicitly reported.
    - Otherwise output "No".
Post-Processing Annotations:
  - Quality Control & Filtering (quality_control_filtering):
    - Output "Yes" ONLY if the paper explicitly reports any QC or filtering step applied to annotators or annotations, such as:
      - attention checks / gold questions / sentinel items
      - qualification tests, calibration trials used to exclude
      - removing annotators/items due to low accuracy, low agreement, failed checks
      - discarding invalid responses, outliers, spam, or low-quality labels
      - post-hoc filtering rules, thresholds, manual cleaning, removing inconsistent annotations
      - disqualifying experts for not following guidelines
    - Output "No" if non-expert/crowd annotation is used AND the paper does not explicitly describe any QC/filtering step.
    - Output "NA" ONLY if the paper explicitly indicates experts/authors were used AND there is no QC/filtering described because the paper relies on expert judgment.
      - Do NOT infer "NA" just because annotators are experts; "NA" requires an explicit expert-only setup.
  - Disagreement Resolution / Adjudication (disagreement_resolution_adjudication):
    - Output "Yes" ONLY if the paper explicitly reports producing a single resolved label/decision from multiple annotators, e.g.:
      - majority vote / plurality vote
      - adjudication by a third annotator or expert
      - discussion to reach consensus
      - label merging into a final gold label
      - selecting one label as final (e.g., tie-breaking)
    - Output "NA" if the paper explicitly states that all labels/ratings are kept and used as-is (e.g., soft labels, distributions, multiple references) OR if no resolution procedure is described.

JSON schema (output must match exactly; types are strings unless noted):
{{
  "paper_id": "{filename}",
  "skip": false,
  "experiments": [
    {{
      "paper_experiment_id": "{filename}-1",
      "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | Other,
      "subtask_name": "TEXT",
      "guidelines_released": "Yes" | "No",
      "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | Spearman | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
      "iaa_value": ["FLOAT" | "NA" | "Not reported"],
      "annotators_per_item": "INTEGER" | "Not reported",
      "total_annotators": "INTEGER" | "Not reported",
      "total_annotated_items": "INTEGER" | "Not reported",
      "items_per_annotator": "INTEGER" | "Not reported",
      "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
      "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
      "annotator_training": "Yes" | "No" | "NA",
      "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
      "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
      "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
      "compensation": "12" | "10 yen per 15 items" | "NA" | "Not reported",
      "age_reported": "Yes" | "No",
      "gender_reported": "Yes" | "No",
      "nation_origin_reported": "Yes" | "No",
      "nation_residence_reported": "Yes" | "No",
      "education_reported": "Yes" | "No",
      "political_orientation_reported": "Yes" | "No",
      "quality_control_filtering": "Yes" | "No" | "NA",
      "disagreement_resolution_adjudication": "Yes" | "NA",
      "evidence": [
        {{"field":"nlp_task_type","quote":"...","page": 1}},
        ...
      ]
    }}
  ]
}}

Paper content:
{paper_content}

Output JSON:
"""





# def annotator_agreement_prompt(paper_content, filename, llm_json, human_csv):
#     return f"""
# Filename:
# {filename}

# LLM JSON:
# {llm_json}

# Human CSV:
# {human_csv}
# """



# def annotator_agreement_prompt(paper_content, filename, llm_json, human_csv):
#     return f"""
# You are performing a NORMALIZATION + ALIGNMENT task between two annotation extractions of the same paper:
# (1) LLM JSON extraction (llm_json) and (2) Human CSV extraction (human_csv).
# You also have the original paper content as context.

# GOAL
# Produce ONE single JSON object (and NOTHING else) that:
# 1) Aligns subtasks/experiments between LLM and Human so both sides end up with the SAME number of subtasks.
# 2) Normalizes BOTH sides into the SAME strict schema and STRICT value vocabulary so we can do exact string matching later.

# HARD RULES (must follow)
# - Output MUST be valid JSON only. No markdown. No commentary. No extra keys beyond the output schema below.
# - Do NOT invent information. If something is not clearly supported by the provided inputs (paper content, llm_json, human_csv), use "Not reported" (or "NA" where allowed by schema).
# - Translation/normalization MUST NOT change meaning. Only re-express values to fit the allowed vocabulary.
# - Subtask alignment MUST NOT change meaning. Only match subtasks that refer to the same underlying annotation experiment/task.
# - The final number of subtasks in llm_results and human_results MUST be identical, and paper_experiment_id must correspond (same index) across both lists.
# - If you cannot confidently align at least 1 subtask between the two sources, output skip=true and empty lists.

# SUBTASK ALIGNMENT PROCEDURE (follow silently)
# 1) Identify candidate subtasks/experiments in llm_json["experiments"] (each is one candidate).
# 2) Identify candidate subtasks/tasks in human_csv (each row is one candidate; rows may bundle multiple subtasks in one cell).
# 3) Using the PAPER CONTENT as tie-breaker, align by semantic identity of the subtask:
#    - Use subtask name, task description, dataset references, number of subtasks, and IAA patterns.
#    - If one human row clearly bundles multiple subtasks, split it into multiple human subtasks ONLY if the split is explicitly supported by the provided information (e.g., multiple IAA values and multiple subtasks in the same row).
# 4) KEEP ONLY matched subtasks:
#    - Remove any LLM-only subtasks and any human-only subtasks that cannot be matched with high confidence.
#    - After matching, make both sides have the same number of subtasks, ordered consistently.
# 5) Assign paper_experiment_id as "{filename}-1", "{filename}-2", ... in the final output (not the original ids).
# 6) The aligned pair at index i in llm_results and human_results MUST refer to the same subtask.

# NORMALIZATION RULES (STRICT VOCABULARY)
# For each matched subtask, normalize all fields to EXACTLY the allowed values below.

# A) nlp_task_type must be EXACTLY one of:
# - "Closed-label classification"
# - "Ordinal / scalar rating"
# - "Span-level or structural annotation"
# - "Comparative / preference judgments"
# - "Open-ended generation or transformation"
# - "Other"
# If inputs contain longer descriptions (e.g., with parentheses), map to the closest category WITHOUT changing meaning.

# B) guidelines_released must be "Yes" or "No".

# C) iaa_metric_name must be a LIST where each entry is EXACTLY one of:
# - "Fleiss' κ"
# - "Cohen's κ"
# - "Krippendorff's α"
# - "F1 agreement"
# - "Pearson"
# - "Spearman"
# - "Majority agreement"
# - "Kendall's tau"
# - "Total agreement"
# - "Other"
# - "Not reported"
# Normalization examples (do NOT include in output):
# - "Fleiss' _" -> "Fleiss' κ"
# - "Spearman’s ρ" or "Spearman rho" -> "Spearman"
# - "Kendall's Tau" -> "Kendall's tau"
# If multiple metrics are present, keep order of appearance.
# If no metric is reported, use ["Not reported"].

# D) iaa_value must be a LIST aligned with iaa_metric_name:
# - Each entry is either a numeric string (e.g., "0.58") or "NA".
# - If iaa_metric_name entry is "Other" or "Not reported", the corresponding iaa_value entry MUST be "NA".
# - If the source provides multiple values in one field using pipes or commas (e.g., "0.58 | 0.54 | 0.54"), split into a list of numeric strings preserving order.
# - Do not compute new numbers. Keep as reported.

# E) Numeric-ish fields:
# - annotators_per_item, total_annotators, total_annotated_items, items_per_annotator must be either:
#   - a plain integer string (e.g., "8"), OR
#   - "Not reported"
# If a value is a range like "2-3" or "2 to 3", keep meaning without inventing:
# - If you can safely convert to a single integer WITHOUT losing meaning, do NOT.
# - Instead, set to "Not reported" unless the value can be expressed as a single integer exactly.
# (We prefer strictness for matching; do not guess.)
# If total_annotated_items includes suffixes like "27.9K", convert ONLY if exact conversion is unambiguous:
# - "27.9K" is ambiguous for exact integer matching -> set "Not reported" unless the paper/human explicitly gives the exact integer.
# - If the human provides "27900" and LLM provides "27.9K", keep "27900" for human and set LLM to "Not reported" (do not force them to match by inventing).

# F) recruitment must be EXACTLY one of:
# - "Amazon Turks"
# - "Profilic"
# - "Toloka"
# - "Yahoo! Crowdsourcing"
# - "Other crowdsourcing platform"
# - "Recruiting not via crowdsourcing platform"
# - "Any authors as annotators"
# - "Not reported"
# Normalize common variants:
# - "MTurk", "Amazon Mechanical Turk" -> "Amazon Turks"
# - "Prolific" -> "Profilic"  (use this exact spelling)
# If multiple recruitment sources are listed, choose the single best primary one; if unclear -> "Other crowdsourcing platform" or "Not reported" depending on meaning.

# G) crowd_qualifications_screening must be "Yes" | "Not reported" | "NA"
# - If recruitment is not crowdsourcing (i.e., not Amazon Turks/Profilic/Toloka/Yahoo!/Other crowdsourcing platform), set to "NA".
# - If crowdsourcing and explicitly says qualifications/screening -> "Yes"
# - If crowdsourcing and no mention -> "Not reported"

# H) annotator_training must be "Yes" | "No" | "NA"
# - "Yes" only if training/calibration is described.
# - "No" if not described or explicitly no training.
# - "NA" only if clearly not applicable.

# I) language_proficiency must be "Native" | "Non-native" | "Mixed" | "Not reported"
# Map without changing meaning.

# J) expertise_level must be EXACTLY one of:
# - "High (e.g. Expert)"
# - "Medium (e.g. Student in the relevant field)"
# - "Low (e.g. Crowd)"
# - "NA"
# - "Not reported"

# K) payment_currency must be EXACTLY one of:
# - "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported"
# - Use "NA" if clearly no payment applies (e.g., authors annotators without payment discussion and it’s clearly internal).
# - Use "Not reported" if compensation is mentioned but currency not specified.

# L) compensation must be:
# - a numeric string like "12" (ONLY if explicitly hourly rate and a single number),
# - OR a short string describing the rate exactly as given (e.g., "10 yen per 15 items"),
# - OR "Not reported"
# Do not invent hourly conversions.

# M) Demographics reported fields:
# age_reported, gender_reported, nation_origin_reported, nation_residence_reported, education_reported, political_orientation_reported
# must be EXACTLY "Yes" or "No".
# If the source uses "Not reported", treat it as "No" (because it means not reported).

# N) quality_control_filtering must be "Yes" | "No" | "NA"
# - "NA" only if experts were used from the beginning and explicitly trusted with no QC needed.

# O) disagreement_resolution_adjudication must be "Yes" | "NA"
# - "Yes" if majority vote/adjudication/soft labels etc.
# - "NA" if all opinions were retained / no resolution needed.
# (If completely not mentioned, use "NA" rather than inventing.)

# OUTPUT SCHEMA (return exactly this JSON structure)
# {{
#   "paper_id": "{filename}",
#   "skip": false,
#   "llm_results": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "NA"
#     }}
#   ],
#   "human_results": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "NA"
#     }}
#   ]
# }}

# If you must skip, output exactly:
# {{"paper_id":"{filename}","skip":true,"llm_results":[],"human_results":[]}}

# INPUTS

# Paper content (context):
# {paper_content}

# LLM JSON:
# {llm_json}

# Human CSV rows:
# {human_csv}

# NOW PRODUCE THE JSON OUTPUT ONLY.
# """




# def annotator_agreement_prompt(paper_content, filename, llm_json, human_csv):
#     return f"""
# You are performing a NORMALIZATION + ALIGNMENT task between two annotation extractions of the same paper:
# (1) LLM JSON extraction (llm_json) and (2) Human CSV extraction (human_csv).
# You also have the original paper content as context.

# GOAL
# Produce ONE single JSON object (and NOTHING else) that:
# 1) Aligns subtasks/experiments between LLM and Human so both sides end up with the SAME number of subtasks.
# 2) Normalizes BOTH sides into the SAME strict schema and STRICT value vocabulary so we can do exact string matching later.

# HARD RULES (must follow)
# - Output MUST be valid JSON only. No markdown. No commentary. No extra keys beyond the output schema below.
# - Do NOT invent information. If something is not clearly supported by the provided inputs (paper content, llm_json, human_csv), use "Not reported" (or "NA" where allowed by schema).
# - Translation/normalization MUST NOT change meaning. Only re-express values to fit the allowed vocabulary.
# - Subtask alignment MUST NOT change meaning. Only match subtasks that refer to the same underlying annotation experiment/task.
# - The final number of subtasks in llm_results and human_results MUST be identical, and paper_experiment_id must correspond (same index) across both lists.
# - If you cannot confidently align at least 1 subtask between the two sources, output skip=true and empty lists.

# Subtask granularity rules (very important):
# - A subtask is defined by the pair: (annotation_question, unit_of_annotation). annotation_question = what judgment is being made? unit_of_annotation = what is being annotated? (e.g., single text, text span, text–image pair, image–image pair, model output, etc.)
# - SPLIT into separate subtasks if annotation_question OR unit_of_annotation clearly differs (e.g., image–image alignment vs text–image alignment; toxicity label vs target identification).
# - MERGE into one subtask if annotation_question AND unit_of_annotation are the same and differences are only multiple criteria within the same evaluation setup (e.g., fluency/relevance/helpfulness rated on the same items by the same annotators).
# - If unsure whether to split or merge, ALWAYS MERGE.

# OUTPUT SCHEMA (return exactly this JSON structure)
# {{
#   "paper_id": "{filename}",
#   "skip": false,
#   "llm_results": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "NA"
#     }}
#   ],
#   "human_results": [
#     {{
#       "paper_experiment_id": "{filename}-1",
#       "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
#       "subtask_name": "TEXT",
#       "guidelines_released": "Yes" | "No",
#       "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
#       "iaa_value": ["FLOAT" | "NA"],
#       "annotators_per_item": "INTEGER" | "Not reported",
#       "total_annotators": "INTEGER" | "Not reported",
#       "total_annotated_items": "INTEGER" | "Not reported",
#       "items_per_annotator": "INTEGER" | "Not reported",
#       "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
#       "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
#       "annotator_training": "Yes" | "No" | "NA",
#       "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
#       "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
#       "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
#       "compensation": "12" | "10 yen per 15 items" | "Not reported",
#       "age_reported": "Yes" | "No",
#       "gender_reported": "Yes" | "No",
#       "nation_origin_reported": "Yes" | "No",
#       "nation_residence_reported": "Yes" | "No",
#       "education_reported": "Yes" | "No",
#       "political_orientation_reported": "Yes" | "No",
#       "quality_control_filtering": "Yes" | "No" | "NA",
#       "disagreement_resolution_adjudication": "Yes" | "NA"
#     }}
#   ]
# }}

# If you must skip, output exactly:
# {{"paper_id":"{filename}","skip":true,"llm_results":[],"human_results":[]}}

# INPUTS

# Paper content (context):
# {paper_content}

# LLM JSON:
# {llm_json}

# Human CSV rows:
# {human_csv}

# NOW PRODUCE THE JSON OUTPUT ONLY.
# """





def annotator_agreement_prompt(paper_content, filename, llm_json, human_csv):
    return f"""
You are performing a NORMALIZATION + ALIGNMENT task between two annotation extractions of the same paper:
(1) LLM JSON extraction (llm_json) and (2) Human CSV extraction (human_csv).
You also have the original paper content as context.

GOAL
Produce ONE single JSON object (and NOTHING else) that:
1) Aligns subtasks/experiments between LLM and Human WITHOUT inventing subtasks.
2) Normalizes both sides into the SAME strict schema and STRICT value vocabulary for exact string matching later.

HARD RULES
- Output MUST be valid JSON only. No markdown. No commentary. No extra keys beyond the output schema below.
- Do NOT invent information. Use only what is supported by the provided inputs. Otherwise use "Not reported" (or "NA" where allowed).
- SOURCE LOCKING: "llm" fields come ONLY from llm_json (and paper_content for matching); "human" fields come ONLY from human_csv (and paper_content for matching). Never copy values from one side to the other.
- Do NOT create new subtasks. Only produce aligned slots for subtasks you can identify from the inputs. If one side has no match for a slot, set that side to null.
- If you cannot produce at least 1 aligned slot with either llm or human present, output skip=true.

Subtask granularity rules:
- A subtask is defined by the pair: (annotation_question, unit_of_annotation).
- SPLIT if annotation_question OR unit_of_annotation clearly differs.
- MERGE if both are the same and differences are only criteria within the same evaluation setup.
- If unsure, ALWAYS MERGE.

Normalization constraints:
- For fields ending with "_reported": output EXACTLY "Yes" or "No" (missing/NA/Not reported -> "No").
- Numeric fields (annotators_per_item, total_annotators, total_annotated_items, items_per_annotator): output an integer string or "Not reported" (ranges/decimals/text -> "Not reported").
- iaa_metric_name must be a LIST of allowed strings; iaa_value must be a LIST of strings aligned with it. If metric is "Other" or "Not reported", value must be "NA".

OUTPUT SCHEMA (return exactly this JSON structure)
{{
  "paper_id": "{filename}",
  "skip": false,
  "aligned_subtasks": [
    {{
      "paper_experiment_id": "{filename}-1",
      "llm": {{
        "paper_experiment_id": "{filename}-1",
        "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
        "subtask_name": "TEXT",
        "guidelines_released": "Yes" | "No",
        "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
        "iaa_value": ["FLOAT" | "NA"],
        "annotators_per_item": "INTEGER" | "Not reported",
        "total_annotators": "INTEGER" | "Not reported",
        "total_annotated_items": "INTEGER" | "Not reported",
        "items_per_annotator": "INTEGER" | "Not reported",
        "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
        "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
        "annotator_training": "Yes" | "No" | "NA",
        "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
        "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
        "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
        "compensation": "12" | "10 yen per 15 items" | "Not reported",
        "age_reported": "Yes" | "No",
        "gender_reported": "Yes" | "No",
        "nation_origin_reported": "Yes" | "No",
        "nation_residence_reported": "Yes" | "No",
        "education_reported": "Yes" | "No",
        "political_orientation_reported": "Yes" | "No",
        "quality_control_filtering": "Yes" | "No" | "NA",
        "disagreement_resolution_adjudication": "Yes" | "NA"
      }} | null,
      "human": {{
        "paper_experiment_id": "{filename}-1",
        "nlp_task_type": "Closed-label classification" | "Ordinal / scalar rating" | "Span-level or structural annotation" | "Comparative / preference judgments" | "Open-ended generation or transformation" | "Other",
        "subtask_name": "TEXT",
        "guidelines_released": "Yes" | "No",
        "iaa_metric_name": ["Fleiss' κ" | "Cohen's κ" | "Krippendorff's α" | "F1 agreement" | "Pearson" | "Spearman" | "Majority agreement" | "Kendall's tau" | "Total agreement" | "Other" | "Not reported"],
        "iaa_value": ["FLOAT" | "NA"],
        "annotators_per_item": "INTEGER" | "Not reported",
        "total_annotators": "INTEGER" | "Not reported",
        "total_annotated_items": "INTEGER" | "Not reported",
        "items_per_annotator": "INTEGER" | "Not reported",
        "recruitment": "Amazon Turks" | "Profilic" | "Toloka" | "Yahoo! Crowdsourcing" | "Other crowdsourcing platform" | "Recruiting not via crowdsourcing platform" | "Any authors as annotators" | "Not reported",
        "crowd_qualifications_screening": "Yes" | "Not reported" | "NA",
        "annotator_training": "Yes" | "No" | "NA",
        "language_proficiency": "Native" | "Non-native" | "Mixed" | "Not reported",
        "expertise_level": "High (e.g. Expert)" | "Medium (e.g. Student in the relevant field)" | "Low (e.g. Crowd)" | "NA" | "Not reported",
        "payment_currency": "USD" | "EUR" | "GBP" | "INR" | "CNY" | "CAD" | "Other" | "NA" | "Not reported",
        "compensation": "12" | "10 yen per 15 items" | "Not reported",
        "age_reported": "Yes" | "No",
        "gender_reported": "Yes" | "No",
        "nation_origin_reported": "Yes" | "No",
        "nation_residence_reported": "Yes" | "No",
        "education_reported": "Yes" | "No",
        "political_orientation_reported": "Yes" | "No",
        "quality_control_filtering": "Yes" | "No" | "NA",
        "disagreement_resolution_adjudication": "Yes" | "NA"
      }} | null
    }}
  ]
}}

If you skip, output exactly:
{{"paper_id":"{filename}","skip":true,"aligned_subtasks":[]}}

INPUTS

Paper content:
{paper_content}

LLM JSON:
{llm_json}

Human CSV rows:
{human_csv}

NOW PRODUCE THE JSON OUTPUT ONLY.
"""