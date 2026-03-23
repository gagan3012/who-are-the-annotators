import argparse
import json
import os
from pathlib import Path

from prompts import extract_human_annotations_from_paper_zero_shot, build_json_fix_prompt
from llm_api import Qwen3VLApi, Qwen3_5VLApi


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", required=True, help="tikz-edit workspace")
    parser.add_argument("--model_id", required=True, help="Model ID for LLM API (e.g. 'Qwen3-VL-2B-Thinking')")
    parser.add_argument("--temperature", type=float, default=0.7, help="temperature")
    parser.add_argument("--top_p", type=float, default=0.8, help="top_p")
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


def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)

    name = "Combined" # Christian, Yanran, Subhadeep, Combined
    input_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Processed"
    out_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Annotation_Extractions_{args.model_id}"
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
    for idx, file in enumerate(input_dir.glob("*.txt")):
        paper_content = file.read_text(encoding="utf-8", errors="replace")
        prompt = extract_human_annotations_from_paper_zero_shot(paper_content, file.name)
        print(f"Processing {file.name} with prompt:\n{prompt}\n")
        response = model_api.request(prompt)
        response = fix_json_with_llm(model_api, response)
        print(f"Extracted annotations for {file.name}:\n{response}\n")
        out_file = out_dir / f"{file.stem}_annotations.json"
        out_file.write_text(response, encoding="utf-8")
        print(f"Saved extracted annotations to: {out_file}\n")
        #break

if __name__ == "__main__":
    main()