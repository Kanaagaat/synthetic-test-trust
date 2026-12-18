"""Check that nothing from val or the test sets can leak into training.

    python final/check_leakage.py

1. Real images: no MD5 (exact copy) and no leakage group is shared between train, val and test.
   A group joins exact copies, near-duplicates (dHash distance <= 28 of 256 bits) and consecutive
   file numbers (same scan series); whole groups were assigned to one split (data/subset_v1/split_config.json).
2. Synthetic training images (train_low, train_full) were generated only from TRAIN references.
3. The synthetic twins of my test set were generated only from TEST references and are not used in training.
4. scripts/leak_check.py also compared every synthetic training image with every real val/test image:
   no near-duplicate (viz/leak_check.json, "n_valtest_near_dup": 0 and "flagged": [] for both batches).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
split = list(csv.DictReader(open(ROOT / "data" / "subset_v1" / "split_manifest.csv")))
split_of = {r["file"]: r["split"] for r in split}

for key in ("md5", "group"):
    where = defaultdict(set)
    for r in split:
        where[r[key]].add(r["split"])
    shared = [k for k, s in where.items() if len(s) > 1]
    print(f"{key:5s}: {len(where)} values, shared between splits: {len(shared)}")
    assert not shared

refs_split = defaultdict(lambda: defaultdict(int))
for r in csv.DictReader(open(ROOT / "generated" / "manifest.csv")):
    if r["purpose"] in ("train_low", "train_full", "s_test") and r["status"] == "labeled":
        for ref in r["refs"].split(";"):
            refs_split[r["purpose"]][split_of.get(ref, "not in subset")] += 1
for purpose, counts in refs_split.items():
    print(f"{purpose:10s} references come from: {dict(counts)}")
assert set(refs_split["train_low"]) == {"train"} and set(refs_split["train_full"]) == {"train"}
assert set(refs_split["s_test"]) == {"test"}

lc = json.load(open(ROOT / "viz" / "leak_check.json"))["batches"]
for b in ("train_low", "train_full"):
    print(f"{b:10s} synthetic train images near-duplicate of a val/test image: {lc[b]['n_valtest_near_dup']}, "
          f"flagged: {len(lc[b]['flagged'])}")
    assert lc[b]["n_valtest_near_dup"] == 0 and not lc[b]["flagged"]
print("OK: no leakage found")
