# Devoir_a.py
import os
import json
from pathlib import Path
from features import extract_forme_features, extract_texture_features

# --- Folder paths directly (no ROOT) ---
FORMES_DIR = Path("Formes")
TEXTURES_DIR = Path("Textures")
FORMES_JSON_DIR = Path("Formes JSON")
TEXTURES_JSON_DIR = Path("Textures JSON")

def ensure_dirs():
    FORMES_JSON_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_JSON_DIR.mkdir(parents=True, exist_ok=True)

def process_formes():
    for p in sorted(FORMES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"]:
            try:
                feats = extract_forme_features(str(p))
                out = {
                    "image": p.name,
                    **feats
                }
                out_path = FORMES_JSON_DIR / (p.stem + ".json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2)
                print(f"✅ Saved Forme features: {out_path}")
            except Exception as e:
                print(f"⚠️ Error processing {p}: {e}")

def process_textures():
    for p in sorted(TEXTURES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"]:
            try:
                feats = extract_texture_features(str(p))
                out = {
                    "image": p.name,
                    **feats
                }
                out_path = TEXTURES_JSON_DIR / (p.stem + ".json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2)
                print(f"✅ Saved Texture features: {out_path}")
            except Exception as e:
                print(f"⚠️ Error processing {p}: {e}")

def main():
    ensure_dirs()
    print("Processing Formes...")
    process_formes()
    print("Processing Textures...")
    process_textures()
    print("✨ Done generating all JSON feature files.")

if __name__ == "__main__":
    main()
