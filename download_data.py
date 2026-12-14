"""Download Online Retail II from UCI and save to data/online_retail_II.xlsx."""
import os, sys, urllib.request, zipfile, io

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
TARGET = os.path.join(DATA_DIR, "online_retail_II.xlsx")

# UCI mirrors the file inside a .zip
URLS = [
    "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx",
]

def already_there():
    return os.path.exists(TARGET) and os.path.getsize(TARGET) > 1_000_000

def try_download():
    for url in URLS:
        try:
            print(f"Trying {url} …")
            with urllib.request.urlopen(url, timeout=60) as r:
                blob = r.read()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    xlsx_names = [n for n in z.namelist() if n.lower().endswith(".xlsx")]
                    if not xlsx_names:
                        raise RuntimeError("No .xlsx inside zip")
                    with z.open(xlsx_names[0]) as src, open(TARGET, "wb") as dst:
                        dst.write(src.read())
            else:
                open(TARGET, "wb").write(blob)
            print(f"✅ Saved {TARGET} ({os.path.getsize(TARGET)/1e6:.1f} MB)")
            return True
        except Exception as e:
            print(f"  failed: {e}")
    return False

if __name__ == "__main__":
    if already_there():
        print(f"✅ {TARGET} already exists — skipping.")
        sys.exit(0)
    if not try_download():
        print("\n❌ Automatic download failed.")
        print("Manual fallback:")
        print("  1. Go to https://archive.ics.uci.edu/dataset/502/online+retail+ii")
        print("  2. Click 'Download' → unzip → place the .xlsx at:")
        print(f"     {os.path.abspath(TARGET)}")
        sys.exit(1)