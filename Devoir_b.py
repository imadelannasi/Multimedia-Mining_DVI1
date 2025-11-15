# Devoir_b.py
import os
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Folder paths
FORMES_DIR = Path("Formes")
TEXTURES_DIR = Path("Textures")
FORMES_JSON_DIR = Path("Formes JSON")
TEXTURES_JSON_DIR = Path("Textures JSON")

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def load_jsons(json_dir):
    items = []
    for p in sorted(json_dir.iterdir()):
        if p.is_file() and p.suffix.lower() == ".json":
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            items.append((p.stem, data))
    return dict(items)

def flatten_feature_vector(data):
    """Flatten any nested feature dict/list into a 1D array."""
    vec = []

    def flatten_any(x):
        if isinstance(x, dict):
            out = []
            for k in sorted(x.keys()):
                out += flatten_any(x[k])
            return out
        elif isinstance(x, list):
            out = []
            for v in x:
                out += flatten_any(v)
            return out
        elif isinstance(x, (int, float)):
            return [float(x)]
        else:
            return []

    vec = flatten_any(data)
    return np.array(vec, dtype=float)

def build_feature_matrix(data_map):
    names = sorted(list(data_map.keys()))
    vecs = []
    max_len = 0
    for name in names:
        v = flatten_feature_vector(data_map[name])
        vecs.append(v)
        max_len = max(max_len, v.size)
    X = np.zeros((len(vecs), max_len), dtype=float)
    for i, v in enumerate(vecs):
        X[i, :v.size] = v
    return names, X

def standardize_matrix(X):
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    sigma[sigma == 0] = 1.0
    Xs = (X - mu) / sigma
    return Xs

def find_top_k_similar(data_map, query_key, k=6, metric="euclidean"):
    names, X = build_feature_matrix(data_map)
    name_to_idx = {n: i for i, n in enumerate(names)}
    Xs = standardize_matrix(X)

    if query_key not in name_to_idx:
        raise KeyError(f"{query_key} not in dataset")

    qidx = name_to_idx[query_key]
    qv = Xs[qidx, :]
    dists = []
    for i, name in enumerate(names):
        if i == qidx:
            continue
        v = Xs[i, :]
        if metric == "cosine":
            denom = (np.linalg.norm(qv) * np.linalg.norm(v))
            dist = 1.0 - float(np.dot(qv, v) / denom) if denom != 0 else 1.0
        else:
            dist = float(np.linalg.norm(qv - v))
        dists.append((name, dist))
    return sorted(dists, key=lambda x: x[1])[:k]

def show_top6(folder_type, chosen_image_name):
    folder_type = folder_type.lower()
    if folder_type == "formes":
        json_dir = FORMES_JSON_DIR
        image_dir = FORMES_DIR
    else:
        json_dir = TEXTURES_JSON_DIR
        image_dir = TEXTURES_DIR

    if not json_dir.exists():
        print(f"❌ JSON folder {json_dir} not found. Run Devoir_a.py first.")
        return

    data_map = load_jsons(json_dir)
    key = Path(chosen_image_name).stem
    if key not in data_map:
        print(f"⚠️ {chosen_image_name} not found in {json_dir}")
        return

    sorted_d = find_top_k_similar(data_map, key, k=6)

    print(f"\n📊 Top 6 similar images to {chosen_image_name} in {folder_type.capitalize()}:")
    for i, (name, dist) in enumerate(sorted_d, start=1):
        print(f"{i}. {name} — distance: {dist:.6f}")

    # Matplotlib display
    imgs, titles = [], []
    chosen_path = next((p for p in image_dir.iterdir() if p.stem == key), None)
    if chosen_path:
        imgs.append(Image.open(chosen_path).convert("RGB"))
        titles.append(f"Query: {chosen_image_name}")

    for name, dist in sorted_d:
        path = next((p for p in image_dir.iterdir() if p.stem == name), None)
        if path:
            imgs.append(Image.open(path).convert("RGB"))
            titles.append(f"{path.name}\nDist: {dist:.4f}")

    n = len(imgs)
    cols = 3
    rows = math.ceil(n / cols)
    plt.figure(figsize=(4 * cols, 3 * rows))
    for i, (im, t) in enumerate(zip(imgs, titles), start=1):
        ax = plt.subplot(rows, cols, i)
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(t, fontsize=10)
    plt.tight_layout()
    plt.show()

# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def main():
    # 🧭 Modify these to choose folder and image
    folder_type = "Formes"         # "Formes" or "Textures"
    chosen_image = "device0-3.gif"   # Example: "apple-3.gif" or "Im01.jpg"

    show_top6(folder_type, chosen_image)

if __name__ == "__main__":
    main()
