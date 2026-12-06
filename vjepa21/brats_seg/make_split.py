"""Patient-level train/val/test split of the BraTS GLI cases (all time points of one patient in one subset).

The original data/BraTS/dataset_splits.csv splits by case (= time point), so 214 of 518 patients are in two or three
subsets. Patient id = case id without the time point suffix (BraTS-GLI-00005-100 -> BraTS-GLI-00005). Patients are
stratified by glioma type and site, then assigned greedily so that each subset gets its share of cases.
Run locally:  python -m brats_seg.make_split --csv data/BraTS/dataset_splits.csv --out splits/brats_patient_70_15_15.json
"""

import argparse
import csv
import json
import random
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fracs", default="0.70,0.15,0.15")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    fracs = dict(zip(["train", "val", "test"], map(float, args.fracs.split(","))))

    cases = defaultdict(list)
    meta = {}
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            case = r["BraTS Subject ID"].strip()
            pat = case.rsplit("-", 1)[0]
            cases[pat].append(case)
            meta[pat] = (r["Glioma type"].strip(), r["Site"].strip())

    rng = random.Random(args.seed)
    strata = defaultdict(list)
    for pat in sorted(cases):
        strata[meta[pat]].append(pat)
    total = sum(len(v) for v in cases.values())
    got = {k: 0 for k in fracs}
    assign = {}
    # big strata first; inside a stratum patients with many time points first so they do not unbalance the end
    for key in sorted(strata, key=lambda k: -len(strata[k])):
        pats = strata[key]
        rng.shuffle(pats)
        pats.sort(key=lambda q: -len(cases[q]))
        n_stratum = sum(len(cases[q]) for q in pats)
        local = {k: 0 for k in fracs}
        for pat in pats:
            # subset with the largest remaining deficit inside the stratum (ties: global deficit)
            sub = max(fracs, key=lambda k: (fracs[k] * n_stratum - local[k], fracs[k] * total - got[k]))
            assign[pat] = sub
            local[sub] += len(cases[pat])
            got[sub] += len(cases[pat])

    out = [dict(name=c, patient=pat, subset=assign[pat], glioma=meta[pat][0], site=meta[pat][1])
           for pat in sorted(cases) for c in sorted(cases[pat])]
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for k in fracs:
        pats = [q for q in assign if assign[q] == k]
        types = defaultdict(int)
        for q in pats:
            types[meta[q][0]] += len(cases[q])
        print(f"{k}: {got[k]} cases, {len(pats)} patients, {dict(types)}")


if __name__ == "__main__":
    main()
