import os, random, shutil

SRC = r"C:\Users\zenon\Documents\training_set\training_set"
DST = "data"
VAL_SPLIT = 0.2          # 20% of images go to validation
MAX_PER_CLASS = 2000     # keeps training fast; raise it if you want more

random.seed(42)
files = [f for f in os.listdir(SRC) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

for cls, folder in [("cat", "cats"), ("dog", "dogs")]:
    imgs = [f for f in files if f.lower().startswith(cls)]
    random.shuffle(imgs)
    imgs = imgs[:MAX_PER_CLASS]
    n_val = int(len(imgs) * VAL_SPLIT)
    splits = {"val": imgs[:n_val], "train": imgs[n_val:]}
    for split, names in splits.items():
        out = os.path.join(DST, split, folder)
        os.makedirs(out, exist_ok=True)
        for n in names:
            shutil.copy(os.path.join(SRC, n), os.path.join(out, n))
    print(f"{folder}: {len(splits['train'])} train, {len(splits['val'])} val")