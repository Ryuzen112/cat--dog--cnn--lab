import os, random, shutil, zipfile, requests

URL = ("https://download.microsoft.com/download/3/E/1/"
       "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip")
ZIP = "catsdogs.zip"
RAW = "raw"
MAX_PER_CLASS = 2000
VAL_SPLIT = 0.2

if not os.path.exists(ZIP):
    print("Downloading (about 800 MB), please wait...")
    with requests.get(URL, stream=True, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(ZIP, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

if not os.path.exists(RAW):
    print("Extracting...")
    zipfile.ZipFile(ZIP).extractall(RAW)

def is_good(path):
    try:
        with open(path, "rb") as f:
            return b"JFIF" in f.peek(10) if hasattr(f, "peek") else b"JFIF" in f.read(10)
    except Exception:
        return False

for d in ("data/train", "data/val"):
    shutil.rmtree(d, ignore_errors=True)

random.seed(42)
for src, folder in [("Cat", "cats"), ("Dog", "dogs")]:
    src_dir = os.path.join(RAW, "PetImages", src)
    imgs = [f for f in os.listdir(src_dir)
            if f.lower().endswith(".jpg") and is_good(os.path.join(src_dir, f))]
    random.shuffle(imgs)
    imgs = imgs[:MAX_PER_CLASS]
    n_val = int(len(imgs) * VAL_SPLIT)
    for split, names in {"val": imgs[:n_val], "train": imgs[n_val:]}.items():
        out = os.path.join("data", split, folder)
        os.makedirs(out, exist_ok=True)
        for n in names:
            shutil.copy(os.path.join(src_dir, n), os.path.join(out, n))
    print(f"{folder}: {len(imgs) - n_val} train, {n_val} val")