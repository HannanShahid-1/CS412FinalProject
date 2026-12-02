import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.metrics import compute_metrics, short_summary

HOG_SIZE = 128
COLOR_BINS = 32
PCA_COMPONENTS = 256
C_VALUES = [1, 10]


# HOG on the grayscale image + HSV color histogram
def extract_features(image_id):
    with Image.open(config.RESIZED_DIR / image_id) as img:
        img = img.convert("RGB").resize((HOG_SIZE, HOG_SIZE), Image.Resampling.BILINEAR)
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    hog_features = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), block_norm="L2-Hys")

    hsv = np.asarray(img.convert("HSV"))
    color_features = np.concatenate([
        np.histogram(hsv[..., channel], bins=COLOR_BINS, range=(0, 256))[0]
        for channel in range(3)
    ]).astype(np.float32)
    color_features /= color_features.sum()

    return np.concatenate([hog_features, color_features]).astype(np.float32)


def load_or_compute_features(df):
    cache = config.FEATURES_DIR / "hog_color.npy"
    if cache.exists():
        return np.load(cache)
    print(f"Extracting features from {len(df)} images...")
    features = Parallel(n_jobs=-1, batch_size=64, verbose=1)(
        delayed(extract_features)(image_id) for image_id in df["image_id"]
    )
    features = np.stack(features)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, features)
    return features


def main():
    df = pd.read_csv(config.SPLIT_CSV)
    X = load_or_compute_features(df)
    y = df["label"].to_numpy()
    print(f"Feature matrix: {X.shape[0]} images x {X.shape[1]} features")

    train, val, test = (df["split"] == s for s in ("train", "val", "test"))

    for name, class_weight in [("svm", None), ("svm_balanced", "balanced")]:
        start = time.time()
        best = None
        for C in C_VALUES:
            model = make_pipeline(
                StandardScaler(),
                PCA(n_components=PCA_COMPONENTS, random_state=0),
                SVC(kernel="rbf", C=C, gamma="scale", class_weight=class_weight),
            )
            model.fit(X[train], y[train])
            val_metrics = compute_metrics(y[val], model.predict(X[val]))
            print(f"{name}  C={C}  val: {short_summary(val_metrics)}")
            if best is None or val_metrics["macro_f1"] > best["val"]["macro_f1"]:
                best = {"C": C, "model": model, "val": val_metrics}

        result = {
            "run": name,
            "settings": {"features": "HOG + HSV color histogram", "pca": PCA_COMPONENTS,
                         "kernel": "rbf", "C": best["C"], "class_weight": class_weight},
            "train_minutes": (time.time() - start) / 60,
            "val": best["val"],
            "test": compute_metrics(y[test], best["model"].predict(X[test])),
        }
        run_dir = config.RUNS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(result, f, indent=2)
        print(f"{name}  best C={best['C']}  test: {short_summary(result['test'])}\n")


if __name__ == "__main__":
    main()
