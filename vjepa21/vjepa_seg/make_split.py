"""Measurement- or patient-level train/val/test split, stratified by class.

All videos of one group go to the same subset. --group_by measurement: the examination session
inferred from the video name. --group_by subject: sessions are additionally merged when they share
a subject number from the name ("pacient 10", "8c x...", Sonoscape/Lumify "<NNN>"), which is the
closest thing to a patient id in this data (no real id exists, see data/DATA.md §5).
Videos without session or subject info (Old_dataset_*, image_*.mp4, ...) are their own group.
Output: list of {"name", "subset", "group"} usable with train_seg.py --split_json.

python -m vjepa_seg.make_split --csv .../frames_label_full_final_all.csv --out splits/measurement_70_15_15.json
python -m vjepa_seg.make_split --csv .../frames_label_v2.csv --group_by subject --out splits/patient_v2_70_15_15.json
--folds K: K stratified group folds instead; writes <out>_fold<k>.json for k = 0..K-1 with
test = fold k, val = fold k+1 (mod K), train = the rest (patient-level cross-validation):
python -m vjepa_seg.make_split --csv .../frames_label_v2.csv --group_by subject --folds 5 --out splits/patient_v2_cv5
"""

import argparse
import collections
import csv
import json
import random
import re

from .classes import CLASSES


def measurement_key(video):
    m = re.search(r"(x\d{6}--\d{6})", video)  # Hitachi: x<YYMMDD>--<HHMMSS> = one examination session
    if m:
        return "hitachi:" + m.group(1)
    m = re.match(r"^Sonoscape_[\d-]+_[\d-]+_(\d{3})_(\d{8})_", video)  # Sonoscape: <NNN>_<date>
    if m:
        return f"sonoscape:{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(\d{3})_image_", video)  # <NNN>_image_<id>.mp4
    if m:
        return "nnn:" + m.group(1)
    return "video:" + video


def subject_key(video):
    """Subject number hint from the name (NOT a verified patient id), or None."""
    for pattern, prefix in [(r"^pacient (\d+)", "pacient"), (r"^(\d+)[a-f] x", "pacient"),
                            (r"^Sonoscape_[\d-]+_[\d-]+_(\d{3})_", "nnn"), (r"^Lumify_(\d{3})_", "nnn"),
                            (r"^(\d{3})[ _]", "nnn")]:
        m = re.match(pattern, video)
        if m:
            return prefix + ":" + str(int(m.group(1)))
    return None


def subject_groups(videos):
    """Union of measurement groups that share a subject hint -> {video: group name}."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for v in videos:
        a = find(measurement_key(v))
        subj = subject_key(v)
        if subj:
            b = find(subj)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {v: find(measurement_key(v)) for v in videos}


def score(assign, groups, stats, total, fracs):
    """Lower is better: per-class frame share in each subset vs target + missing-class penalty."""
    s = 0.0
    for c in CLASSES:
        if total[c] == 0:
            continue
        n_groups_c = sum(1 for g in groups if stats[g][c])
        for k, frac in fracs.items():
            share = sum(stats[g][c] for g in groups if assign[g] == k) / total[c]
            s += abs(share - frac)
            if share == 0 and n_groups_c >= 3:
                s += 1.0
            # a class seen in only one group of val/test gives a one-patient score: ask for >= 2 when possible
            if n_groups_c >= 6 and sum(1 for g in groups if assign[g] == k and stats[g][c]) < 2:
                s += 0.5
    for k, frac in fracs.items():
        share = sum(stats[g]["_frames"] for g in groups if assign[g] == k) / total["_frames"]
        s += 2 * abs(share - frac)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fracs", default="0.7,0.15,0.15")
    p.add_argument("--trials", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group_by", choices=["measurement", "subject"], default="measurement")
    p.add_argument("--folds", type=int, default=0, help="K > 0: K cross-validation folds instead of train/val/test")
    args = p.parse_args()
    if args.folds:
        fracs = {f"fold{k}": 1 / args.folds for k in range(args.folds)}
        fill_order = list(fracs)
    else:
        fracs = dict(zip(["train", "val", "test"], [float(x) for x in args.fracs.split(",")]))
        fill_order = ["test", "val", "train"]

    with open(args.csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["type"] == "polygon" and r["polygon_label"] in CLASSES]
    all_videos = sorted({r["name_cvat"] for r in rows})
    group_of = subject_groups(all_videos) if args.group_by == "subject" else {v: measurement_key(v) for v in all_videos}

    videos_of = collections.defaultdict(set)
    stats = collections.defaultdict(collections.Counter)  # group -> annotated frames per class
    seen = set()
    for r in rows:
        g = group_of[r["name_cvat"]]
        videos_of[g].add(r["name_cvat"])
        key = (r["name_cvat"], r["frame"], r["polygon_label"])
        if key not in seen:
            seen.add(key)
            stats[g][r["polygon_label"]] += 1
        if (r["name_cvat"], r["frame"]) not in seen:
            seen.add((r["name_cvat"], r["frame"]))
            stats[g]["_frames"] += 1
    groups = sorted(videos_of)
    total = collections.Counter()
    for g in groups:
        total.update(stats[g])

    rng = random.Random(args.seed)
    best, best_assign = None, None
    for _ in range(args.trials):
        order = groups[:]
        rng.shuffle(order)
        assign, acc = {}, 0
        for g in order:  # fill the subsets in fill_order by cumulative frame share
            share, bound = acc / total["_frames"], 0.0
            for k in fill_order:
                bound += fracs[k]
                assign[g] = k
                if share < bound:
                    break
            acc += stats[g]["_frames"]
        sc = score(assign, groups, stats, total, fracs)
        if best is None or sc < best:
            best, best_assign = sc, assign

    out = [dict(name=v, subset=best_assign[g], group=g) for g in groups for v in sorted(videos_of[g])]
    if args.folds:
        for k in range(args.folds):
            role = {f"fold{k}": "test", f"fold{(k + 1) % args.folds}": "val"}
            fold = [dict(e, subset=role.get(e["subset"], "train"), fold=e["subset"]) for e in out]
            with open(f"{args.out}_fold{k}.json", "w") as f:
                json.dump(fold, f, indent=1)
    else:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)

    print(f"{len(groups)} {args.group_by} groups, {len(out)} videos, score {best:.3f}")
    print(f"{'':20s}" + "".join(f"{k:>16s}" for k in fracs))
    for c in ["_frames"] + CLASSES:
        row = []
        for k in fracs:
            n = sum(stats[g][c] for g in groups if best_assign[g] == k)
            ng = sum(1 for g in groups if best_assign[g] == k and stats[g][c])
            row.append(f"{n:6d} ({n / max(total[c], 1):4.0%}) g{ng:<3d}")
        print(f"{c:20s}" + "".join(f"{x:>16s}" for x in row))
    print("videos per subset:", dict(collections.Counter(e["subset"] for e in out)))


if __name__ == "__main__":
    main()
