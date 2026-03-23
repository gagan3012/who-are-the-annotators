import argparse
import json
import os
from pathlib import Path

import fitz


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", required=True, help="tikz-edit workspace")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also scan subfolders for PDFs",
    )
    return parser.parse_args()


def extract_text_from_pdf(pdf_path: Path) -> dict:
    """
    Extract text from a PDF with PyMuPDF.
    Returns dict with 'text', 'pages', and simple per-page stats.
    """
    doc = fitz.open(pdf_path)
    page_count = doc.page_count

    page_texts = []
    page_stats = []

    for i in range(page_count):
        page = doc.load_page(i)

        text = page.get_text("text") or ""

        if not text.strip():
            blocks = page.get_text("blocks")
            block_texts = []
            for b in blocks:
                if len(b) >= 5 and isinstance(b[4], str) and b[4].strip():
                    block_texts.append(b[4].strip())
            text = "\n\n".join(block_texts)

        page_texts.append(text)
        page_stats.append(
            {
                "page_index": i,
                "chars": len(text),
                "nonempty": bool(text.strip()),
            }
        )

    doc.close()

    full_text = "\n\n".join(
        [f"--- Page {i+1} ---\n{t}" for i, t in enumerate(page_texts)]
    )

    return {
        "text": full_text,
        "pages": page_count,
        "page_stats": page_stats,
    }



def main():
    args = arg_parser()
    work_dir = Path(args.work_dir)

    name = "Combined_New" # Christian, Yanran, Subhadeep, Combined
    pdf_dirs_christian = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / name
    out_dir = work_dir / "Who_Are_Annotators" / "Processed_PDFs" / f"{name}_Processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "extraction_manifest.jsonl"

    if not pdf_dirs_christian.exists():
        raise FileNotFoundError(f"Input directory does not exist: {pdf_dirs_christian}")

    pattern = "**/*.pdf" if args.recursive else "*.pdf"
    pdf_paths = sorted(pdf_dirs_christian.glob(pattern))

    if not pdf_paths:
        print(f"No PDFs found in: {pdf_dirs_christian} (recursive={args.recursive})")
        return

    with manifest_path.open("w", encoding="utf-8") as mf:
        for pdf_path in pdf_paths:
            try:
                result = extract_text_from_pdf(pdf_path)

                out_txt = out_dir / f"{pdf_path.stem}.txt"
                out_txt.write_text(result["text"], encoding="utf-8", errors="replace")

                record = {
                    "pdf": str(pdf_path),
                    "out_txt": str(out_txt),
                    "pages": result["pages"],
                    "page_stats": result["page_stats"],
                }
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")

                nonempty_pages = sum(1 for s in result["page_stats"] if s["nonempty"])
                print(f"{pdf_path.name}: {result['pages']} pages, {nonempty_pages} non-empty -> {out_txt.name}")

            except Exception as e:
                err_record = {"pdf": str(pdf_path), "error": repr(e)}
                mf.write(json.dumps(err_record, ensure_ascii=False) + "\n")
                print(f"{pdf_path.name}: {e}")

    print(f"\nDone. Text files in: {out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()