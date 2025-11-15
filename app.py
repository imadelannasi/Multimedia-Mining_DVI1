# app.py
from flask import Flask, render_template, url_for
from pathlib import Path
import json
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from io import BytesIO
import base64
from features import *  # reuse extraction + distance logic from before

app = Flask(__name__)

FORMES_DIR = Path("Formes")
TEXTURES_DIR = Path("Textures")
FORMES_JSON_DIR = Path("Formes JSON")
TEXTURES_JSON_DIR = Path("Textures JSON")

# ------------------ Helper utilities ---------------------
def image_to_base64(path, size=(160, 160)):
    img = Image.open(path).convert("RGB")
    img.thumbnail(size)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def load_jsons(json_dir):
    data = {}
    for p in json_dir.glob("*.json"):
        with open(p, "r", encoding="utf-8") as f:
            data[p.stem] = json.load(f)
    return data

def flatten_feature_vector(data):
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
    return (X - mu) / sigma

def prepare_features(data_map):
    names = []
    vecs = []
    for name, data in data_map.items():
        vec = flatten_feature_vector(data)
        if len(vec) == 0:
            continue
        vecs.append(vec)
        names.append(name)
    # Pad to equal length
    maxlen = max(len(v) for v in vecs)
    X = np.zeros((len(vecs), maxlen))
    for i, v in enumerate(vecs):
        X[i, :len(v)] = v
    # Standardize and normalize
    X = StandardScaler().fit_transform(X)
    X = normalize(X)
    return names, X

def find_top_k_similar(data_map, query_key, k=6):
    names, X = prepare_features(data_map)
    if query_key not in names:
        print(f"⚠️ Query {query_key} not found in JSONs.")
        return []
    idx = names.index(query_key)
    sims = cosine_similarity(X[idx:idx+1], X).flatten()
    # Higher similarity = more similar
    pairs = [(names[i], 1 - sims[i]) for i in range(len(names)) if i != idx]
    pairs.sort(key=lambda x: x[1])
    return pairs[:k]

# ------------------ Flask Routes ---------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/gallery/<category>")
def gallery(category):
    category = category.lower()
    if category == "formes":
        image_dir = FORMES_DIR
    else:
        image_dir = TEXTURES_DIR
    images = [
        {"name": p.name, "data": image_to_base64(p)}
        for p in sorted(image_dir.glob("*.*"))
    ]
    return render_template("gallery.html", category=category.capitalize(), images=images)

@app.route("/results/<category>/<image_name>")
def results(category, image_name):
    category = category.lower()
    if category == "formes":
        json_dir = FORMES_JSON_DIR
        image_dir = FORMES_DIR
    else:
        json_dir = TEXTURES_JSON_DIR
        image_dir = TEXTURES_DIR

    data_map = load_jsons(json_dir)
    query_stem = Path(image_name).stem
    top = find_top_k_similar(data_map, query_stem, k=6)

    query_path = image_dir / image_name
    query_b64 = image_to_base64(query_path, size=(200, 200))
    results = []
    for name, dist in top:
        path = image_dir / f"{name}{query_path.suffix}"
        if not path.exists():
            # fallback search
            matches = list(image_dir.glob(f"{name}.*"))
            if not matches:
                continue
            path = matches[0]
        results.append({
            "name": path.name,
            "data": image_to_base64(path, size=(180, 180)),
            "dist": f"{dist:.4f}"
        })

    return render_template(
        "results.html",
        category=category.capitalize(),
        query_name=image_name,
        query_img=query_b64,
        results=results
    )

if __name__ == "__main__":
    app.run(debug=True)
