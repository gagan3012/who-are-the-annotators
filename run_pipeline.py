"""
Full annotation-extraction pipeline runner.

Modes
─────
  full      Run everything end-to-end (PDF→text, extraction, agreement).
  submit    PDF→text + submit both batch jobs, then exit.  Prints batch_ids.
  resume    Resume previously submitted batch jobs using their batch_ids.

Examples
────────
  # 1. Run the whole pipeline synchronously (waits for batches to finish):
  python run_pipeline.py --mode full

  # 2. Submit batches and come back later:
  python run_pipeline.py --mode submit
  #    → prints: extraction_batch_id = batch_xxx
  #    (agreement is submitted automatically after extraction finishes)

  # 3. Resume only the extraction step:
  python run_pipeline.py --mode resume --extraction_batch_id batch_xxx

  # 4. Resume only the agreement step (extraction results must already exist):
  python run_pipeline.py --mode resume --agreement_batch_id batch_yyy

  # 5. Resume both at once:
  python run_pipeline.py --mode resume --extraction_batch_id batch_xxx --agreement_batch_id batch_yyy
"""

import argparse
import json
import sys
from pathlib import Path

# ── locate project root ──────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent                # …/Who_Are_Annotators
WORK_DIR   = SCRIPT_DIR.parent                              # …/Scripts
PDFS_ROOT  = SCRIPT_DIR / "Processed_PDFs"

NAME = "Combined"

PDF_DIR       = PDFS_ROOT / NAME                             # raw PDFs
TXT_DIR       = PDFS_ROOT / f"{NAME}_Processed"              # text files
CSV_PATH      = PDFS_ROOT / f"{NAME}_CSV_Annotations" / "annotations_combined_total.csv"


# ── helpers ───────────────────────────────────────────────────────────────────

def resolve_model_id(cli_model: str | None) -> str:
    """Return the model name to use (CLI > env > default)."""
    if cli_model:
        return cli_model
    try:
        from azure_openai_api import AZURE_ENGINE_NAME
        if AZURE_ENGINE_NAME:
            return AZURE_ENGINE_NAME
    except Exception:
        pass
    return "gpt-4.1"


def banner(msg: str) -> None:
    sep = "=" * 60
    print(f"\n{sep}\n  {msg}\n{sep}\n")


# ── Step 1: PDF → text ───────────────────────────────────────────────────────

def step_pdf_to_text() -> None:
    """Convert every PDF in Combined/ to a .txt file in Combined_Processed/."""
    from pdf_to_text import extract_text_from_pdf

    TXT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR}")
        return

    manifest_path = TXT_DIR / "extraction_manifest.jsonl"

    already = {p.stem for p in TXT_DIR.glob("*.txt")}
    to_process = [p for p in pdfs if p.stem not in already]

    if not to_process:
        print(f"All {len(pdfs)} PDFs already converted → {TXT_DIR}")
        return

    print(f"Converting {len(to_process)}/{len(pdfs)} PDFs …")

    with manifest_path.open("a", encoding="utf-8") as mf:
        for pdf_path in to_process:
            try:
                result = extract_text_from_pdf(pdf_path)
                out_txt = TXT_DIR / f"{pdf_path.stem}.txt"
                out_txt.write_text(result["text"], encoding="utf-8", errors="replace")

                record = {
                    "pdf": str(pdf_path),
                    "out_txt": str(out_txt),
                    "pages": result["pages"],
                }
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")

                nonempty = sum(1 for s in result["page_stats"] if s["nonempty"])
                print(f"  {pdf_path.name}: {result['pages']} pp, {nonempty} non-empty → {out_txt.name}")
            except Exception as e:
                print(f"  {pdf_path.name}: ERROR – {e}")

    print(f"Text files in: {TXT_DIR}")


# ── Step 2: Extraction (batch) ───────────────────────────────────────────────

def step_extraction(
    model_id: str,
    *,
    submit_only: bool = False,
    resume_batch_id: str | None = None,
    use_blob: bool = False,
    compact: bool = False,
) -> None:
    """Run or submit the extraction batch job."""
    from azure_openai_api import AzureOpenAIApi
    # Import main of the batch script so we can call it with crafted args
    import llm_extraction_batch as ext_mod

    extractions_dir = PDFS_ROOT / f"{NAME}_Extractions_{model_id}"
    extractions_dir.mkdir(parents=True, exist_ok=True)

    # Build a fake argparse.Namespace matching what the script expects
    fake_args = argparse.Namespace(
        work_dir=str(WORK_DIR),
        model_id=model_id,
        temperature=0.2,
        top_p=0.1,
        max_tokens=10000,
        compact_prompt=compact,
        input_dir=str(TXT_DIR),
        output_dir=str(extractions_dir),
        single_file=None,
        skip_existing=True,
        use_blob=use_blob,
        batch_size=0,
        sync=False,
        submit_only=submit_only and (resume_batch_id is None),
        resume=resume_batch_id,
    )

    # Monkey-patch arg_parser so the module uses our args
    original_parser = ext_mod.arg_parser
    ext_mod.arg_parser = lambda: fake_args
    try:
        ext_mod.main()
    finally:
        ext_mod.arg_parser = original_parser


# ── Step 3: Agreement (batch) ────────────────────────────────────────────────

def step_agreement(
    model_id: str,
    *,
    submit_only: bool = False,
    resume_batch_id: str | None = None,
    use_blob: bool = False,
) -> None:
    """Run or submit the agreement batch job."""
    import llm_human_agreement_batch as agr_mod

    extractions_dir = PDFS_ROOT / f"{NAME}_Extractions_{model_id}"
    agreement_dir   = PDFS_ROOT / f"{NAME}_Agreement_batch_{model_id}"
    agreement_dir.mkdir(parents=True, exist_ok=True)

    if not list(extractions_dir.glob("*_annotations.json")):
        print(f"No extraction results found in {extractions_dir} – run extraction first.")
        return

    fake_args = argparse.Namespace(
        work_dir=str(WORK_DIR),
        model_id=model_id,
        llm_extractions_dir=str(extractions_dir),
        human_csv=str(CSV_PATH),
        output_dir=str(agreement_dir),
        no_llm_matching=False,
        use_blob=use_blob,
        temperature=0.2,
        submit_only=submit_only and (resume_batch_id is None),
        resume=resume_batch_id,
    )

    original_parser = agr_mod.arg_parser
    agr_mod.arg_parser = lambda: fake_args
    try:
        agr_mod.main()
    finally:
        agr_mod.arg_parser = original_parser


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full annotation-extraction pipeline runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--mode",
        choices=["full", "submit", "resume"],
        default="full",
        help="full  = run everything end-to-end (default)\n"
             "submit = submit batch jobs + exit\n"
             "resume = resume with batch_ids",
    )
    p.add_argument("--model_id", default=None, help="Azure deployment name (default: AZURE_ENGINE_NAME env var)")
    p.add_argument("--use_blob", action="store_true", help="Use Azure Blob Storage for batch I/O")
    p.add_argument("--compact", action="store_true", help="Use compact extraction prompt")
    p.add_argument("--extraction_batch_id", default=None, help="Batch ID to resume extraction")
    p.add_argument("--agreement_batch_id", default=None, help="Batch ID to resume agreement")
    p.add_argument("--skip_pdf", action="store_true", help="Skip PDF-to-text step")
    p.add_argument("--extraction_only", action="store_true", help="Run only the extraction step")
    p.add_argument("--agreement_only", action="store_true", help="Run only the agreement step")
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    model_id = resolve_model_id(args.model_id)
    print(f"Model: {model_id}")
    print(f"Work dir: {WORK_DIR}")

    run_extraction = not args.agreement_only
    run_agreement  = not args.extraction_only

    # ── mode: full ────────────────────────────────────────────────────────
    if args.mode == "full":
        if run_extraction:
            if not args.skip_pdf:
                banner("Step 1 / 3 — PDF → Text")
                step_pdf_to_text()

            banner("Step 2 / 3 — Extraction (Batch)")
            step_extraction(model_id, use_blob=args.use_blob, compact=args.compact)

        if run_agreement:
            banner("Step 3 / 3 — LLM-Human Agreement (Batch)")
            step_agreement(model_id, use_blob=args.use_blob)

        banner("Pipeline complete")

    # ── mode: submit ──────────────────────────────────────────────────────
    elif args.mode == "submit":
        if run_extraction:
            if not args.skip_pdf:
                banner("Step 1 — PDF → Text")
                step_pdf_to_text()

            banner("Step 2 — Submit Extraction Batch")
            step_extraction(model_id, submit_only=True, use_blob=args.use_blob, compact=args.compact)

        if run_agreement:
            # Agreement needs extraction results to exist.
            # If extraction was only submitted (not completed), we can't
            # build the agreement batch yet — warn the user.
            extractions_dir = PDFS_ROOT / f"{NAME}_Extractions_{model_id}"
            if list(extractions_dir.glob("*_annotations.json")):
                banner("Step 3 — Submit Agreement Batch")
                step_agreement(model_id, submit_only=True, use_blob=args.use_blob)
            else:
                print("\n** Extraction results not available yet.")
                print("   After resuming extraction, submit the agreement batch separately:")
                print(f"   uv run run.py --mode submit --agreement_only\n")

        print("\n** Save the batch_ids printed above and resume later with:")
        print(f"   uv run run.py --mode resume --extraction_batch_id <ID> --agreement_batch_id <ID>\n")

    # ── mode: resume ──────────────────────────────────────────────────────
    elif args.mode == "resume":
        if not args.extraction_batch_id and not args.agreement_batch_id:
            print("Error: --mode resume requires at least one of "
                  "--extraction_batch_id or --agreement_batch_id")
            sys.exit(1)

        if args.extraction_batch_id:
            banner(f"Resuming Extraction — {args.extraction_batch_id}")
            step_extraction(
                model_id,
                resume_batch_id=args.extraction_batch_id,
                use_blob=args.use_blob,
                compact=args.compact,
            )

        if args.agreement_batch_id:
            banner(f"Resuming Agreement — {args.agreement_batch_id}")
            step_agreement(
                model_id,
                resume_batch_id=args.agreement_batch_id,
                use_blob=args.use_blob,
            )

        banner("Resume complete")


if __name__ == "__main__":
    main()
