"""Install dependencies, fetch the dataset, and train all artifacts.

Run from this project directory with: python bootstrap.py
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(script_or_args):
    command = [sys.executable, *script_or_args]
    print("\\n▶ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)

def main():
    run(["-m", "pip", "install", "-r", "requirements.txt"])
    run(["download_data.py"])
    run(["train_models.py"])

    expected = [
        "data/online_retail_II.xlsx",
        "data/clean.parquet",
        "data/rfm.parquet",
        "data/rules.parquet",
        "data/top_products.parquet",
        "models/kmeans.pkl",
        "models/scaler.pkl",
        "models/rules.pkl",
    ]
    missing = [name for name in expected if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("Setup incomplete; missing: " + ", ".join(missing))

    print("\\n✅ Setup complete. Launch with: python -m streamlit run app.py")

if __name__ == "__main__":
    main()
