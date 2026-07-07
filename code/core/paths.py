from pathlib import Path
import os

# Get project root directory by searching for .git or data directory
def find_project_root():
    current_dir = Path(__file__).resolve().parent
    while current_dir != current_dir.parent:
        if (current_dir / '.git').exists() or (current_dir / 'data').exists():
            return current_dir
        current_dir = current_dir.parent
    raise FileNotFoundError("Could not find project root (no .git or data directory found)")

PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data"
CODEBOOK_DIR = DATA_DIR / "codebooks"
TRAIN_DEV_TEST_DIR = DATA_DIR / "train_dev_test"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
BEHAVORIAL_RESULTS = RESULTS_DIR / "behavioral_results"
ZERO_SHOT_RESULTS = RESULTS_DIR / "zero_shot_results"
FINETUNED_MODELS_DIR = PROJECT_ROOT / "finetuned_models"
FINETUNED_RESULTS_DIR = RESULTS_DIR / "fine_tuned_results"
TABLES_AND_FIGURES_DIR = PROJECT_ROOT / "tables_and_figures"

# Verify paths exist
for path in [DATA_DIR, RAW_DATA_DIR, CODEBOOK_DIR, TRAIN_DEV_TEST_DIR, FINETUNED_MODELS_DIR, RESULTS_DIR,
             TABLES_AND_FIGURES_DIR]:
    if not path.exists():
        raise FileNotFoundError(f"Required directory not found: {path}")