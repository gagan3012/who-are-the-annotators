# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "openai>=1.40",
#   "python-dotenv",
#   "azure-storage-blob",
#   "pandas",
#   "tqdm",
#   "PyMuPDF",
# ]
# ///
"""
Thin wrapper so the full pipeline can be launched with:

    uv run run.py                          # default: --mode full
    uv run run.py --mode submit
    uv run run.py --mode resume --extraction_batch_id batch_xxx
    uv run run.py --mode resume --agreement_batch_id  batch_yyy

All flags are forwarded to run_pipeline.main().
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path so local imports work
_project_root = str(Path(__file__).resolve().parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from run_pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
