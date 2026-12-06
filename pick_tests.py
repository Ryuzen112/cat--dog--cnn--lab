import os, random, shutil
from PIL import Image

N = 10
random.seed(7)
os.makedirs("test_images", exist_ok=True)

def used(cls):
    names = set()
    for split in ("train", "val"):
        p = os.path.join("data", split, cls)
        if os.path.isdir(p):
            names |= set(os.listdir(p))
    return names

def pick(src_folder, cls):
    src = os.path.join("raw", "PetImages", src_folder)
    skip = used(cls)
    files = [f for f in os.listdir(src) if f.lower().endswith(".jpg") and f not in skip]
    random.shuffle(files)
    good = []
    for f in files:
        try:
            Image.open(os.path.join(src, f)).convert("RGB").load()
            good.append(os.path.join(src, f))
        except Exception:
            continue
        if len(good) == N // 2:
            break
    return good

cats, dogs = pick("Cat", "cats"), pick("Dog", "dogs")

print("EXPECTED = {")
for i in range(1, N + 1):
    label, src = ("Cat", cats[(i - 1) // 2]) if i % 2 == 1 else ("Dog", dogs[(i - 1) // 2])
    name = f"test_sample_{i:02d}.jpg"
    shutil.copy(src, os.path.join("test_images", name))
    print(f'    "{name}": "{label}",')
print("}")