from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
RAW_IMAGES = RAW_DIR / "train_images"
RAW_LABELS = RAW_DIR / "train.csv"
RESIZED_DIR = ROOT / "data" / "resized"
FEATURES_DIR = ROOT / "data" / "features"
SPLIT_CSV = ROOT / "data" / "split.csv"

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# same order as the kaggle labels 0-4
CLASS_NAMES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
CLASS_FULL_NAMES = [
    "Cassava Bacterial Blight",
    "Cassava Brown Streak Disease",
    "Cassava Green Mottle",
    "Cassava Mosaic Disease",
    "Healthy",
]
NUM_CLASSES = len(CLASS_NAMES)

CACHE_SIZE = (512, 384)  # width, height
IMG_SIZE = 384

SPLIT_SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
