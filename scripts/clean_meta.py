import os, json

ROOT = "data/synthetic/v1_qc_10k"
IMG = os.path.join(ROOT, "images")
MSK = os.path.join(ROOT, "masks")
SKT = os.path.join(ROOT, "sketches")

with open(os.path.join(ROOT, "meta.json"), "r") as f:
    meta = json.load(f)

clean = []
for r in meta:
    fn = r["file"]
    if (
        os.path.exists(os.path.join(IMG, fn)) and
        os.path.exists(os.path.join(MSK, fn)) and
        os.path.exists(os.path.join(SKT, fn))
    ):
        clean.append(r)

print(f"Original: {len(meta)}")
print(f"Cleaned : {len(clean)}")

with open(os.path.join(ROOT, "meta_clean.json"), "w") as f:
    json.dump(clean, f, indent=2)
