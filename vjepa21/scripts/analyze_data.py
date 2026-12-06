"""Read-only analysis of the APVV_Lung revision_8 dataset; the numbers in data/DATA.md come from here.

It reads only metadata (CSV / JSON / pickles / CVAT annotations / PNG headers) and the pixel
values of the binary MASK PNGs. It never decodes ultrasound frames and writes nothing under data/.

Requirements: Python 3.9+, numpy, Pillow, pandas (pandas only to read the zip-compressed pickles).
On the Mac the system python3 lacks these; it was run with an existing conda env interpreter:
    /opt/homebrew/Caskroom/miniconda/base/envs/rehapiano/bin/python3 -I scripts/analyze_data.py \
        --root data/APVV_Lung/revision_8 --out <scratch>/data_report.json  > report.txt
Runtime about 15 s on the Mac (skip mask pixel statistics with --no-mask-pixels).
Run from the repo root (default --root / --split are relative to it).
"""

import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import re
import struct
import sys

CLASSES = ["lung", "spleen", "liver", "aline", "bline", "lung_atelectasis",
           "lungslidingabsent", "lungslidingpresent", "pleural_effusion"]
FLAG_COLS = ["aline", "bline", "liver", "lung", "lung_atelectasis", "lungpoint", "lungslidingabsent",
             "lungslidingpresent", "pleural_effusion", "s1", "s2", "spleen"]

C = collections.Counter
DD = collections.defaultdict


# ----------------------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def png_size(path):
    """(width, height, bit_depth, color_type) from the IHDR chunk, without decoding pixels."""
    with open(path, "rb") as f:
        head = f.read(29)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h, bd, ct = struct.unpack(">IIBB", head[16:26])
    return w, h, bd, ct


def device_of(name):
    """Device / source inferred from the video name (verified against probe_type where available)."""
    if name.startswith("Sonoscape_"):
        return "Sonoscape"
    if name.startswith("Lumify_"):
        return "Lumify"
    if name.startswith("Old_dataset_"):
        return "old_dataset"
    if re.search(r"x\d{6}--\d{6}", name) or re.match(r"^\d{6}[ab]\.AVI$", name):
        return "Hitachi"
    if re.search(r"(^|_)image_\d+(_A)?\.mp4$", name):
        return "Lumify"  # Philips Lumify export name image_<id>.mp4
    return "other"


def measurement_key(video):  # copy of vjepa_seg/make_split.py
    m = re.search(r"(x\d{6}--\d{6})", video)
    if m:
        return "hitachi:" + m.group(1)
    m = re.match(r"^Sonoscape_[\d-]+_[\d-]+_(\d{3})_(\d{8})_", video)
    if m:
        return f"sonoscape:{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(\d{3})_image_", video)
    if m:
        return "nnn:" + m.group(1)
    return "video:" + video


def subject_hint(video):
    """Best-effort subject number from the name (NOT a verified patient id)."""
    m = re.match(r"^pacient (\d+)", video)
    if m:
        return "pacient" + m.group(1)
    m = re.match(r"^(\d+)[a-f] x", video)
    if m:
        return "pacient" + m.group(1)
    m = re.match(r"^Sonoscape_[\d-]+_[\d-]+_(\d{3})_", video)
    if m:
        return "nnn" + m.group(1)
    m = re.match(r"^Lumify_(\d{3})_", video)
    if m:
        return "nnn" + m.group(1)
    m = re.match(r"^(\d{3})[ _]", video)
    if m:
        return "nnn" + m.group(1)
    return None


def lumify_image_id(video):
    m = re.search(r"image_(\d+)(?:_A)?\.mp4$", video)
    return m.group(1) if m else None


def crop_box(usg_area, width, height, margin=1.3):  # copy of vjepa_seg/data.py
    if usg_area is None:
        return 0, 0, width, height
    y0, y1, xa, xb = usg_area
    if not (0 <= y0 < y1 <= height + 1 and y1 - y0 >= 0.25 * height and 0 <= xa < xb <= width + 1):
        return 0, 0, width, height
    side = int(round(min(margin * (y1 - y0), width, height)))
    cx, cy = (xa + xb) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    return left, top, left + side, top + side


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def quantiles(xs, qs=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)):
    xs = sorted(xs)
    if not xs:
        return {}
    return {q: xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] for q in qs}


# ----------------------------------------------------------------------------- sections
def tree(root, R):
    out = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if d.startswith("."):
            continue
        if os.path.isdir(p):
            n_files, size, exts = 0, 0, C()
            for dp, dn, fn in os.walk(p):
                for f in fn:
                    if f == ".DS_Store":
                        continue
                    n_files += 1
                    size += os.path.getsize(os.path.join(dp, f))
                    exts[os.path.splitext(f)[1].lower() or "(none)"] += 1
            out[d + "/"] = dict(files=n_files, size_mb=round(size / 2**20, 1), ext=dict(exts.most_common()))
        else:
            out[d] = dict(size_mb=round(os.path.getsize(p) / 2**20, 2))
    R["tree"] = out


def csv_section(root, R):
    res = {}
    full = read_csv(os.path.join(root, "frames_label_full.csv"))
    wmp = read_csv(os.path.join(root, "frames_label_full_with_mask_path.csv"))
    fin = read_csv(os.path.join(root, "frames_label_full_final_all.csv"))
    pol = read_csv(os.path.join(root, "polygons.csv"))
    for name, rows in [("frames_label_full.csv", full), ("frames_label_full_with_mask_path.csv", wmp),
                       ("frames_label_full_final_all.csv", fin), ("polygons.csv", pol)]:
        res[name] = dict(
            rows=len(rows), columns=list(rows[0].keys()),
            unique_videos=len({r["name_cvat"] for r in rows}),
            unique_frames=len({(r["name_cvat"], r["frame"]) for r in rows}),
            unique_frame_id=len({r.get("frame_id") for r in rows}) if "frame_id" in rows[0] else None,
            unique_polygon_id=len({r["polygon_id"] for r in rows}) if "polygon_id" in rows[0] else None,
        )
    # with_mask_path: duplicated rows of frames_label_full?
    k_full = C((r["name_cvat"], r["frame"]) for r in full)
    k_wmp = C((r["name_cvat"], r["frame"]) for r in wmp)
    res["with_mask_path_vs_full"] = dict(
        same_frame_set=set(k_full) == set(k_wmp),
        rows_per_frame_full=dict(C(k_full.values())),
        rows_per_frame_with_mask_path=dict(C(k_wmp.values())),
        frame_id_overlap=len({r["frame_id"] for r in full} & {r["frame_id"] for r in wmp}),
    )
    # does with_mask_path row count == number of polygons per frame?
    npoly = C((r["name_cvat"], r["frame"]) for r in fin)
    res["with_mask_path_vs_full"]["rows_equal_polygons_per_frame"] = sum(
        1 for k in k_wmp if k_wmp[k] == npoly.get(k, 0)) / max(len(k_wmp), 1)
    # final_all: type / label
    res["final_all_type_label"] = {f"{t}|{l}": n for (t, l), n in sorted(C((r["type"], r["polygon_label"]) for r in fin).items())}
    res["polygons_csv_type_label"] = {f"{t}|{l}": n for (t, l), n in sorted(C((r["type"], r["polygon_label"]) for r in pol).items())}
    # polygons.csv vs final_all
    key = lambda r: (r["name_cvat"], r["frame"], r["polygon_label"], r["points"])
    s_fin, s_pol = C(key(r) for r in fin), C(key(r) for r in pol)
    res["polygons_vs_final"] = dict(
        only_in_polygons_csv=sum((s_pol - s_fin).values()), only_in_final=sum((s_fin - s_pol).values()),
        polygon_id_overlap=len({r["polygon_id"] for r in pol} & {r["polygon_id"] for r in fin}),
        videos_only_in_polygons=sorted({r["name_cvat"] for r in pol} - {r["name_cvat"] for r in fin}),
        labels_only_in_polygons=dict(C(k[2] for k in (s_pol - s_fin).elements())),
    )
    # duplicated identical polygons within final_all
    res["final_duplicate_polygons"] = sum(v - 1 for v in s_fin.values() if v > 1)
    # flag columns consistent with polygon labels?
    flags_by_frame = {}
    for r in full:
        flags_by_frame[(r["name_cvat"], r["frame"])] = {c for c in FLAG_COLS if r[c] == "True"}
    labels_by_frame = DD(set)
    for r in fin:
        labels_by_frame[(r["name_cvat"], r["frame"])].add(r["polygon_label"])
    res["flags_equal_polygon_labels"] = sum(1 for k in flags_by_frame if flags_by_frame[k] == labels_by_frame.get(k, set()))
    res["frames_in_full_not_in_final"] = len(set(flags_by_frame) - set(labels_by_frame))
    res["frames_in_final_not_in_full"] = len(set(labels_by_frame) - set(flags_by_frame))
    # usg area sanity
    bad = 0
    for r in full:
        y0, y1, x0, x1 = (float(r[f"frame_usg_area_idx_{i}"]) for i in range(4))
        if not (y0 < y1 and x0 < x1):
            bad += 1
    res["full_bad_usg_area_rows"] = bad
    R["csv"] = res
    return full, fin, pol


def pickles(root, R):
    import pandas as pd
    out = {}
    v = pd.read_pickle(os.path.join(root, "video.pkl"), compression="zip")
    fr = pd.read_pickle(os.path.join(root, "frames.pkl"), compression="zip")
    po = pd.read_pickle(os.path.join(root, "polygon.pkl"), compression="zip")
    for n, df in [("video.pkl", v), ("frames.pkl", fr), ("polygon.pkl", po)]:
        out[n] = dict(rows=int(len(df)), columns=list(df.columns))
    out["video.pkl"]["task_status"] = v["task_status"].value_counts().to_dict()
    out["video.pkl"]["project_class"] = v["project_class"].value_counts().to_dict()
    out["video.pkl"]["fps"] = {str(k): int(n) for k, n in v["fps"].round(2).value_counts().items()}
    out["video.pkl"]["resolution"] = {f"{x}x{y}": int(n) for (x, y), n in
                                      v.groupby(["video_resolution_x", "video_resolution_y"]).size().items()}
    out["frames.pkl"]["videos"] = int(fr["name_cvat"].nunique())
    R["pickles"] = out
    videos = {r["name_cvat"]: r for r in v.to_dict("records")}
    frames_per_video = fr.groupby("name_cvat").size().to_dict()
    usg_by_frame = {(r[0], int(r[1])): (r[2], r[3], r[4], r[5]) for r in fr[[
        "name_cvat", "frame", "frame_usg_area_idx_0", "frame_usg_area_idx_1",
        "frame_usg_area_idx_2", "frame_usg_area_idx_3"]].itertuples(index=False)}
    return videos, frames_per_video, usg_by_frame


def disk_section(root, R, videos, frames_per_video):
    res = {}
    vf_dir, vm_dir = os.path.join(root, "video_frames"), os.path.join(root, "video_masks")
    vf = sorted(d for d in os.listdir(vf_dir) if os.path.isdir(os.path.join(vf_dir, d)))
    vm = sorted(d for d in os.listdir(vm_dir) if os.path.isdir(os.path.join(vm_dir, d)))
    res["video_frames_dirs"] = len(vf)
    res["video_masks_dirs"] = len(vm)
    res["zips_in_video_frames"] = sorted(f for f in os.listdir(vf_dir) if f.endswith(".zip"))
    res["zips_in_video_masks"] = sorted(f for f in os.listdir(vm_dir) if f.endswith(".zip"))
    res["dirs_not_in_video_pkl"] = sorted(set(vf) - set(videos))
    res["video_pkl_not_on_disk"] = sorted(set(videos) - set(vf))
    n_frames, noncontig, size_by_video, mismatch_len = {}, [], {}, []
    for d in vf:
        files = [f for f in os.listdir(os.path.join(vf_dir, d)) if f.startswith("frame_") and f.endswith(".png")]
        idx = sorted(int(f[6:-4]) for f in files)
        n_frames[d] = len(idx)
        if idx != list(range(len(idx))):
            noncontig.append(d)
        size_by_video[d] = png_size(os.path.join(vf_dir, d, "frame_0.png"))
        L = videos.get(d, {}).get("length")
        if L is not None and int(L) != len(idx):
            mismatch_len.append((d, int(L), len(idx), frames_per_video.get(d)))
    res["frames_total"] = sum(n_frames.values())
    res["frames_per_video_quantiles"] = quantiles(list(n_frames.values()))
    res["noncontiguous_videos"] = noncontig
    res["video_pkl_length_vs_disk_mismatch"] = mismatch_len[:50]
    res["n_length_mismatch"] = len(mismatch_len)
    res["frame_png_mode"] = dict(C(f"bitdepth{s[2]}_colortype{s[3]}" for s in size_by_video.values() if s))
    res["frame_png_size_vs_video_pkl"] = sum(
        1 for d, s in size_by_video.items() if s and d in videos and
        (s[0], s[1]) == (int(videos[d]["video_resolution_x"]), int(videos[d]["video_resolution_y"])))
    # cropped
    cf = os.path.join(root, "cropped", "video_frames")
    cm = os.path.join(root, "cropped", "video_masks")
    n_cf = sum(len(os.listdir(os.path.join(cf, d))) for d in os.listdir(cf) if os.path.isdir(os.path.join(cf, d)))
    n_cm = sum(len(os.listdir(os.path.join(cm, d))) for d in os.listdir(cm) if os.path.isdir(os.path.join(cm, d)))
    res["cropped_frames_files"] = n_cf
    res["cropped_masks_files"] = n_cm
    sizes = C()
    for d in sorted(os.listdir(cf))[:400]:
        p = os.path.join(cf, d, "frame_0.png")
        if os.path.isfile(p):
            s = png_size(p)
            sizes[f"{s[0]}x{s[1]}"] += 1
    res["cropped_frame0_sizes_top"] = dict(sizes.most_common(12))
    res["n_distinct_cropped_sizes"] = len(sizes)
    R["disk"] = res
    return n_frames, size_by_video


def cropped_vs_usg(root, R, usg_by_frame):
    """Is cropped/video_frames/<v>/frame_N.png exactly the usg_area box (y0:y1, x0:x1)? Checked on frame_0 of every video."""
    match, total, examples = 0, 0, []
    for (v, f), (y0, y1, x0, x1) in usg_by_frame.items():
        if f != 0:
            continue
        p = os.path.join(root, "cropped", "video_frames", v, "frame_0.png")
        if not os.path.isfile(p):
            continue
        w, h = png_size(p)[:2]
        total += 1
        if abs(w - (x1 - x0)) <= 1 and abs(h - (y1 - y0)) <= 1:
            match += 1
        elif len(examples) < 5:
            examples.append(dict(video=v, cropped=(w, h), usg=(y0, y1, x0, x1)))
    R["disk"]["cropped_equals_usg_box_frame0"] = f"{match}/{total}"
    R["disk"]["cropped_mismatch_examples"] = examples


def masks_section(root, R, fin, size_by_video, usg_by_frame, do_pixels):
    import numpy as np
    from PIL import Image
    res = {}
    vm_dir = os.path.join(root, "video_masks")
    on_disk = set()
    for d in os.listdir(vm_dir):
        if os.path.isdir(os.path.join(vm_dir, d)):
            for f in os.listdir(os.path.join(vm_dir, d)):
                if f.endswith(".png"):
                    on_disk.add(f"/video_masks/{d}/{f}")
    csv_masks = {r["mask_path"] for r in fin}
    res["mask_files_on_disk"] = len(on_disk)
    res["csv_mask_paths"] = len(csv_masks)
    res["csv_masks_missing_on_disk"] = len(csv_masks - on_disk)
    res["disk_masks_not_in_csv"] = len(on_disk - csv_masks)
    res["csv_frames_missing_on_disk"] = sum(
        1 for p in {r["frame_path"] for r in fin} if not os.path.isfile(os.path.join(root, p.lstrip("/"))))
    name_ok = sum(1 for r in fin if os.path.basename(r["mask_path"]) ==
                  f"frame_{r['frame']}_{r['polygon_label']}_{r['polygon_id']}.png")
    res["mask_name_pattern_ok"] = f"{name_ok}/{len(fin)}"
    cropped_missing = sum(1 for r in fin if not os.path.isfile(os.path.join(root, r["mask_cropped_path"])))
    res["cropped_masks_missing"] = cropped_missing
    if not do_pixels:
        R["masks"] = res
        return None
    area_full = DD(list)   # class -> fraction of whole frame
    area_crop = DD(list)   # class -> fraction of the training crop (crop_box, margin 1.3)
    inside_crop = C()
    retained = DD(list)  # class -> fraction of mask area kept by the crop, for polygons that are cut
    empty = C()
    size_mismatch = 0
    values = C()
    per_frame_union = DD(lambda: DD(lambda: None))
    for i, r in enumerate(fin):
        p = os.path.join(root, r["mask_path"].lstrip("/"))
        if not os.path.isfile(p):
            continue
        m = np.asarray(Image.open(p).convert("L"))
        if i < 300:
            values.update(np.unique(m).tolist())
        b = m > 127
        H, W = b.shape
        s = size_by_video.get(r["name_cvat"])
        if s and (W, H) != (s[0], s[1]):
            size_mismatch += 1
        a = int(b.sum())
        lab = r["polygon_label"] if r["type"] == "polygon" else f"{r['polygon_label']}({r['type']})"
        if a == 0:
            empty[lab] += 1
        area_full[lab].append(a / (H * W))
        usg = None
        try:
            usg = tuple(float(r[f"frame_usg_area_idx_{k}"]) for k in range(4))
        except ValueError:
            pass
        l, t, rr, bb = crop_box(usg, W, H)
        ac = int(b[t:bb, l:rr].sum())
        area_crop[lab].append(ac / ((rr - l) * (bb - t)))
        if a:
            inside_crop[lab + ("|inside" if ac == a else "|cut")] += 1
            if ac < a:
                retained[lab].append(ac / a)
    res["mask_pixel_values_sample"] = sorted(values)
    res["mask_size_mismatch_vs_frame"] = size_mismatch
    res["empty_masks_by_class"] = dict(empty)
    res["area_frac_of_frame_median"] = {k: round(sorted(v)[len(v) // 2], 4) for k, v in area_full.items()}
    res["area_frac_of_crop_quantiles"] = {k: {str(q): round(x, 4) for q, x in quantiles(v, (0.1, 0.5, 0.9)).items()}
                                          for k, v in area_crop.items()}
    res["polygons_fully_inside_crop"] = dict(inside_crop)
    res["cut_polygons_area_kept_quantiles"] = {k: {str(q): round(x, 3) for q, x in quantiles(v, (0.1, 0.5, 0.9)).items()}
                                               for k, v in retained.items()}
    res["polygons_losing_over_5pct_area"] = dict(C(k for k, v in retained.items() for x in v if x < 0.95))
    R["masks"] = res


def classes_section(R, fin, videos, n_frames, vcat):
    res = {}
    poly = [r for r in fin if r["type"] == "polygon" and r["polygon_label"] in CLASSES]
    frames = DD(set)
    for r in poly:
        frames[(r["name_cvat"], int(r["frame"]))].add(r["polygon_label"])
    labelled_videos = {v for v, _ in frames}
    res["annotated_frames"] = len(frames)
    res["videos_with_polygons"] = len(labelled_videos)
    res["videos_without_polygons"] = len(set(n_frames) - labelled_videos)
    res["polygons"] = len(poly)
    per = {}
    for c in CLASSES:
        fr = [k for k, s in frames.items() if c in s]
        vids = {v for v, _ in fr}
        per[c] = dict(polygons=sum(1 for r in poly if r["polygon_label"] == c), frames=len(fr),
                      frame_share=pct(len(fr), len(frames)), videos=len(vids),
                      measurements=len({measurement_key(v) for v in vids}),
                      subjects_hint=len({subject_hint(v) or v for v in vids}),
                      devices=dict(C(device_of(v) for v in vids)))
    res["per_class"] = per
    # polygons per frame per class (instances)
    inst = DD(C)
    for r in poly:
        inst[r["polygon_label"]][(r["name_cvat"], r["frame"])] += 1
    res["max_instances_per_frame"] = {c: max(inst[c].values()) for c in inst}
    res["mean_instances_per_frame"] = {c: round(sum(inst[c].values()) / len(inst[c]), 2) for c in inst}
    # co-occurrence (frames)
    co = {a: {b: sum(1 for s in frames.values() if a in s and b in s) for b in CLASSES} for a in CLASSES}
    res["cooccurrence_frames"] = co
    res["labels_per_frame"] = dict(sorted(C(len(s) for s in frames.values()).items()))
    res["top_label_sets"] = [(" + ".join(sorted(s)), n) for s, n in C(frozenset(s) for s in frames.values()).most_common(15)]
    # frame step between annotated frames
    steps = C()
    for v in labelled_videos:
        fs = sorted(f for vv, f in frames if vv == v)
        steps.update(b - a for a, b in zip(fs, fs[1:]))
    res["annotated_frame_step"] = dict(steps.most_common(10))
    res["annotated_frames_per_video_quantiles"] = quantiles(
        [sum(1 for vv, _ in frames if vv == v) for v in labelled_videos])
    res["annotated_frame_zero_based_mod10"] = dict(C(f % 10 for _, f in frames))
    # per device / per category
    dev = DD(lambda: dict(videos=0, labelled_videos=0, frames_total=0, annotated_frames=0))
    cat = DD(lambda: dict(videos=0, labelled_videos=0, frames_total=0, annotated_frames=0, classes=C()))
    for v in n_frames:
        d = device_of(v)
        dev[d]["videos"] += 1
        dev[d]["frames_total"] += n_frames[v]
        cs = vcat.get(v, ["?"])
        for c in cs:
            cat[c]["videos"] += 1
            cat[c]["frames_total"] += n_frames[v]
        if v in labelled_videos:
            dev[d]["labelled_videos"] += 1
            for c in cs:
                cat[c]["labelled_videos"] += 1
    for (v, f), s in frames.items():
        dev[device_of(v)]["annotated_frames"] += 1
        for c in vcat.get(v, ["?"]):
            cat[c]["annotated_frames"] += 1
            cat[c]["classes"].update(s)
    res["per_device"] = {k: dict(v) for k, v in dev.items()}
    res["per_cvat_folder"] = {k: {**{kk: vv for kk, vv in v.items() if kk != "classes"},
                                  "frames_per_class": dict(v["classes"].most_common())} for k, v in cat.items()}
    # resolution / fps per device
    rd = DD(C)
    fd = DD(C)
    for v, info in videos.items():
        rd[device_of(v)][f"{info['video_resolution_x']}x{info['video_resolution_y']}"] += 1
        fd[device_of(v)][round(float(info["fps"]), 2)] += 1
    res["resolution_by_device"] = {k: dict(v) for k, v in rd.items()}
    res["fps_by_device"] = {k: {str(a): b for a, b in v.items()} for k, v in fd.items()}
    res["device_of_other"] = sorted(v for v in n_frames if device_of(v) == "other")
    res["unlabelled_videos"] = sorted(set(n_frames) - labelled_videos)
    res["unlabelled_frames_total"] = sum(n_frames[v] for v in res["unlabelled_videos"])
    res["unlabelled_by_device"] = dict(C(device_of(v) for v in res["unlabelled_videos"]))
    res["unlabelled_by_folder"] = dict(C(c for v in res["unlabelled_videos"] for c in vcat.get(v, ["?"])))
    # frames with both sliding present and absent
    res["frames_sliding_present_and_absent"] = sum(
        1 for s in frames.values() if "lungslidingpresent" in s and "lungslidingabsent" in s)
    res["videos_sliding_present_and_absent"] = len(
        {v for v in labelled_videos if any("lungslidingpresent" in s for (vv, _), s in frames.items() if vv == v)
         and any("lungslidingabsent" in s for (vv, _), s in frames.items() if vv == v)})
    R["classes"] = res
    return frames


def cvat_section(root, R, fin, videos):
    """Raw CVAT exports: shapes and tracks per label, which tasks map to which video."""
    res = {}
    base = os.path.join(root, "cvat_project_raw_unzip")
    vcat = DD(list)
    task_rows = []
    shape_lab, track_lab, track_kf = C(), C(), C()
    raw_frames = DD(set)  # (video, label) -> frames annotated (shapes + non-outside track keyframes)
    status = C()
    label_set = set()
    dup_tasks = C()
    video_files = C()
    for folder in sorted(os.listdir(base)):
        fp = os.path.join(base, folder)
        if not os.path.isdir(fp):
            continue
        for task in sorted(os.listdir(fp)):
            tp = os.path.join(fp, task)
            if not os.path.isfile(os.path.join(tp, "task.json")):
                continue
            t = json.load(open(os.path.join(tp, "task.json"), encoding="utf-8"))
            label_set |= {l["name"] for l in t["labels"]}
            name = t["name"]
            dup_tasks[name] += 1
            status[t["status"]] += 1
            vcat[name].append(folder)
            for dp, dn, fn in os.walk(os.path.join(tp, "data")):
                for f in fn:
                    if f.lower().endswith((".mp4", ".avi")):
                        video_files[os.path.splitext(f)[1].lower()] += 1
            a = json.load(open(os.path.join(tp, "annotations.json"), encoding="utf-8"))
            ns = nt = 0
            for job in a:
                for s in job["shapes"]:
                    shape_lab[(s["type"], s["label"])] += 1
                    raw_frames[(name, s["label"])].add(s["frame"])
                    ns += 1
                for tr in job["tracks"]:
                    types = "/".join(sorted({s["type"] for s in tr["shapes"]}))
                    track_lab[(types, tr["label"])] += 1
                    for s in tr["shapes"]:
                        if not s["outside"]:
                            track_kf[(s["type"], tr["label"])] += 1
                            raw_frames[(name, tr["label"])].add(s["frame"])
                    nt += 1
            task_rows.append((folder, task, name, t["status"], ns, nt))
    res["tasks"] = len(task_rows)
    res["task_status"] = dict(status)
    res["videos_in_tasks"] = len(dup_tasks)
    res["video_files_in_tasks"] = dict(video_files)
    res["videos_in_several_tasks"] = {k: (v, vcat[k]) for k, v in dup_tasks.items() if v > 1}
    res["task_videos_not_on_disk"] = sorted(set(dup_tasks) - set(videos))
    res["disk_videos_without_task"] = sorted(set(videos) - set(dup_tasks))
    res["cvat_label_set"] = sorted(label_set)
    res["shapes_by_type_label"] = {f"{a}|{b}": n for (a, b), n in shape_lab.most_common()}
    res["tracks_by_type_label"] = {f"{a}|{b}": n for (a, b), n in track_lab.most_common()}
    res["track_keyframes_not_outside"] = {f"{a}|{b}": n for (a, b), n in track_kf.most_common()}
    res["tracks_by_folder"] = dict(C(r[0] for r in task_rows if r[5]))
    res["tracks_total_by_folder"] = {f: sum(r[5] for r in task_rows if r[0] == f) for f in {r[0] for r in task_rows}}
    # compare annotated frames per label: raw CVAT vs CSV
    csv_frames = DD(set)
    for r in fin:
        csv_frames[(r["name_cvat"], r["polygon_label"])].add(int(r["frame"]))
    cmp_ = {}
    for lab in sorted({l for _, l in raw_frames} | {l for _, l in csv_frames}):
        raw = sum(len(s) for (v, l), s in raw_frames.items() if l == lab)
        cs = sum(len(s) for (v, l), s in csv_frames.items() if l == lab)
        missing = sum(len(s - csv_frames.get((v, l), set())) for (v, l), s in raw_frames.items() if l == lab)
        vids_missing = len({v for (v, l), s in raw_frames.items() if l == lab and s - csv_frames.get((v, l), set())})
        cmp_[lab] = dict(raw_cvat_frames=raw, csv_frames=cs, raw_frames_absent_from_csv=missing,
                         videos_affected=vids_missing)
    res["raw_vs_csv_frames_per_label"] = cmp_
    R["cvat"] = res
    return {k: sorted(set(v)) for k, v in vcat.items()}


def folds_section(root, R, split, labelled_frames):
    res = {}
    sub_of = {e["name"]: e["subset"] for e in split}
    for d in ["ablines/AAAAAAA", "ablines/AAAAAAB", "pleura_segmentation/all_probes_01"]:
        info = {}
        test_sets, all_names = [], set()
        labels = C()
        for k in range(10):
            j = json.load(open(os.path.join(root, d, "video", f"fold_{k}.json"), encoding="utf-8"))
            all_names |= {e["name"] for e in j}
            test_sets.append({e["name"] for e in j if e["subset"] == "test"})
            if k == 0:
                labels = C(e.get("label") for e in j)
                info["keys"] = sorted(set().union(*[e.keys() for e in j]))
                info["probe"] = dict(C(e.get("probe") for e in j)) if "probe" in j[0] else None
        union = set().union(*test_sets)
        info["videos"] = len(all_names)
        info["labels_fold0"] = {str(k): v for k, v in labels.items()}
        info["test_size_per_fold"] = [len(s) for s in test_sets]
        info["test_sets_disjoint"] = sum(len(s) for s in test_sets) == len(union)
        info["test_union_covers_all"] = len(union) == len(all_names)
        info["names_not_on_disk"] = sorted(n for n in all_names if n not in labelled_frames["all_videos"])
        info["current_split_of_these_videos"] = dict(C(sub_of.get(n, "not_in_split") for n in all_names))
        # measurement leakage inside the folds: same measurement_key in train and test
        leaks = []
        for k, ts in enumerate(test_sets):
            tr = all_names - ts
            g_te = {measurement_key(n) for n in ts}
            g_tr = {measurement_key(n) for n in tr}
            leaks.append(len(g_te & g_tr - {g for g in g_te if g.startswith("video:")}))
        info["measurement_groups_shared_train_test_per_fold"] = leaks
        dfc = os.path.join(root, d, "df_frames_full.csv")
        if os.path.isfile(dfc):
            with open(dfc, encoding="utf-8") as f:
                info["df_frames_full_rows"] = sum(1 for _ in f) - 1
        res[d] = info
    # meaning of ablines labels: compare with frame flags in full_filtered_videos_and_frames.json
    j = json.load(open(os.path.join(root, "ablines", "full_filtered_videos_and_frames.json"), encoding="utf-8"))
    lab_flags = DD(C)
    for e in j:
        for fr in e["frames_only_label"]:
            lab_flags[e["label"]].update(c for c in FLAG_COLS if fr.get(c))
        lab_flags[e["label"]]["_videos"] += 1
        lab_flags[e["label"]]["_frames"] += len(e["frames_only_label"])
    res["ablines_full_filtered"] = dict(
        videos=len(j), label_probe=dict(C(f"{e['label']}|{e['probe_type']}" for e in j)),
        flags_per_label={str(k): dict(v) for k, v in lab_flags.items()},
        same_as_t=open(os.path.join(root, "ablines", "t"), "rb").read() ==
        open(os.path.join(root, "ablines", "full_filtered_videos_and_frames.json"), "rb").read())
    # what is in the folds per label (category folder)
    R["folds"] = res
    return j


def mmode_section(root, R, split, labelled_videos, vcat, n_frames):
    j = json.load(open(os.path.join(root, "mmode", "sliding_metafile.json"), encoding="utf-8"))
    sub_of = {e["name"]: e["subset"] for e in split}
    res = dict(entries=len(j), keys=sorted(set().union(*[e.keys() for e in j])),
               classes=dict(C(e["video_class"] for e in j)),
               with_cut_interval=sum(1 for e in j if e["cut_interval"]),
               not_on_disk=sorted(e["video_name"] for e in j if e["video_name"] not in n_frames),
               unlabelled_videos_covered=sum(1 for e in j if e["video_name"] not in labelled_videos),
               class_by_folder={}, class_by_device={}, in_current_split=dict(C(sub_of.get(e["video_name"], "not_in_split") for e in j)))
    cbf = DD(C)
    cbd = DD(C)
    for e in j:
        for c in vcat.get(e["video_name"], ["?"]):
            cbf[e["video_class"]][c] += 1
        cbd[e["video_class"]][device_of(e["video_name"])] += 1
    res["class_by_folder"] = {k: dict(v) for k, v in cbf.items()}
    res["class_by_device"] = {k: dict(v) for k, v in cbd.items()}
    res["unlabelled_by_class"] = dict(C(e["video_class"] for e in j if e["video_name"] not in labelled_videos))
    R["mmode"] = res


def generated_section(root, R):
    res = {}
    for d in sorted(glob.glob(os.path.join(root, "generated_data", "*"))):
        if not os.path.isdir(d):
            continue
        info = dict(files=sum(len(f) for _, _, f in os.walk(d)))
        c = os.path.join(d, "generated_data_frame_full.csv")
        if os.path.isfile(c):
            rows = read_csv(c)
            info["csv_rows"] = len(rows)
            info["flags"] = dict(C(k for r in rows for k in FLAG_COLS if r[k] == "True"))
            info["label"] = dict(C(r["label"] for r in rows))
            info["size"] = dict(C(f"{r['size_h']}x{r['size_w']}" for r in rows))
        res[os.path.basename(d)] = info
    R["generated"] = res


def identity_section(R, split, n_frames, labelled_videos):
    res = {}
    sub_of = {e["name"]: e["subset"] for e in split}
    res["split_videos"] = len(split)
    res["split_subsets"] = dict(C(e["subset"] for e in split))
    res["split_groups"] = len({e["group"] for e in split})
    res["split_group_kinds"] = dict(C(e["group"].split(":")[0] for e in {e["group"]: e for e in split}.values()))
    # same Lumify image id under two names
    by_id = DD(list)
    for v in n_frames:
        i = lumify_image_id(v)
        if i:
            by_id[i].append(v)
    dups = {i: vs for i, vs in by_id.items() if len(vs) > 1}
    res["lumify_same_image_id_pairs"] = {i: [(v, n_frames[v], v in labelled_videos, sub_of.get(v)) for v in vs]
                                         for i, vs in dups.items()}
    # subjects hint across subsets
    subj = DD(set)
    for e in split:
        h = subject_hint(e["name"])
        if h:
            subj[h].add(e["subset"])
    res["subject_hints_in_several_subsets"] = {k: sorted(v) for k, v in subj.items() if len(v) > 1}
    res["n_subject_hints"] = len(subj)
    R["identity"] = res
    return dups


def duplicate_frames(root, R, dups, n_frames):
    """Byte-level md5 of frame files of videos that share a Lumify image id (no decoding)."""
    res = {}
    for i, vs in dups.items():
        hashes = []
        for v in vs:
            p = os.path.join(root, "video_frames", v)
            hs = []
            for k in (0, n_frames[v] // 2):
                with open(os.path.join(p, f"frame_{k}.png"), "rb") as f:
                    hs.append(hashlib.md5(f.read()).hexdigest()[:10])
            hashes.append(hs)
        res[i] = dict(videos=vs, frames=[n_frames[v] for v in vs], identical_frame0_and_mid=all(h == hashes[0] for h in hashes))
    R["duplicate_frames"] = res


def raw_cvat_annotations(root):
    """video -> label -> set(frames) from raw CVAT (shapes + non-outside track keyframes), plus source counts."""
    raw = DD(lambda: DD(set))
    src = DD(C)
    track_info = DD(C)
    for f in glob.glob(os.path.join(root, "cvat_project_raw_unzip", "*", "task_*", "annotations.json")):
        name = json.load(open(f.replace("annotations.json", "task.json"), encoding="utf-8"))["name"]
        for job in json.load(open(f, encoding="utf-8")):
            for s in job["shapes"]:
                raw[name][s["label"]].add(s["frame"])
                src[name]["shape"] += 1
            for tr in job["tracks"]:
                kf = [s for s in tr["shapes"] if not s["outside"]]
                for s in kf:
                    raw[name][tr["label"]].add(s["frame"])
                    src[name]["track_keyframe"] += 1
                types = {s["type"] for s in tr["shapes"]}
                track_info[name]["tracks"] += 1
                if types != {"polygon"}:
                    track_info[name]["non_polygon_tracks(" + "/".join(sorted(types)) + ")"] += 1
                if len(kf) > 1:
                    track_info[name]["multi_keyframe_tracks"] += 1
    return raw, src, track_info


def extras_section(root, R, fin, full, frames, vcat, n_frames):
    res = {}
    labelled = {v for v, _ in frames}
    unl = set(n_frames) - labelled
    raw, src, track_info = raw_cvat_annotations(root)
    csvf = DD(set)
    for r in fin:
        csvf[r["name_cvat"]].add((int(r["frame"]), r["polygon_label"]))
    # 1) "unlabelled" videos that do have CVAT annotations (tracks dropped by the CSV export)
    hidden = {v: {l: len(s) for l, s in raw[v].items()} for v in sorted(unl) if raw.get(v)}
    res["unlabelled_with_raw_cvat_annotations"] = len(hidden)
    res["unlabelled_with_raw_cvat_annotations_frames"] = sum(
        len({f for s in raw[v].values() for f in s}) for v in hidden)
    res["hidden_annotations_per_video"] = {v: dict(d, folder=vcat.get(v), source=dict(src[v])) for v, d in hidden.items()}
    tot_frames, tot_vids = C(), C()
    for v, d in hidden.items():
        for l, n in d.items():
            tot_frames[l] += n
            tot_vids[l] += 1
    res["hidden_frames_per_label"] = dict(tot_frames)
    res["hidden_videos_per_label"] = dict(tot_vids)
    res["hidden_by_folder"] = dict(C(c for v in hidden for c in vcat.get(v, ["?"])))
    res["hidden_by_device"] = dict(C(device_of(v) for v in hidden))
    # measurements per class if the hidden annotations were added
    meas = DD(set)
    vids = DD(set)
    for (v, f), s in frames.items():
        for c in s:
            meas[c].add(measurement_key(v))
            vids[c].add(v)
    for v, d in hidden.items():
        for c in d:
            meas[c].add(measurement_key(v))
            vids[c].add(v)
    res["with_hidden_videos_measurements_per_class"] = {c: (len(vids[c]), len(meas[c])) for c in CLASSES}
    # labelled videos where raw CVAT has more frames than the CSV
    extra = {}
    for v in labelled:
        m = {l: len({f for f in s if (f, l) not in csvf[v]}) for l, s in raw.get(v, {}).items()}
        m = {l: n for l, n in m.items() if n}
        if m:
            extra[v] = m
    res["labelled_videos_with_extra_raw_frames"] = extra
    res["track_info"] = {v: dict(d) for v, d in track_info.items()
                         if any(k != "tracks" for k in d)}
    truly = sorted(v for v in unl if not raw.get(v))
    res["truly_unannotated_videos"] = len(truly)
    res["truly_unannotated_frames"] = sum(n_frames[v] for v in truly)
    res["truly_unannotated_by_device"] = dict(C(device_of(v) for v in truly))
    res["truly_unannotated_by_folder"] = dict(C(c for v in truly for c in vcat.get(v, ["?"])))
    res["truly_unannotated_list"] = truly
    # 2) pleura_segmentation videos == videos with lungslidingpresent polygons?
    lsp = {v for (v, f), s in frames.items() if "lungslidingpresent" in s}
    lsa = {v for (v, f), s in frames.items() if "lungslidingabsent" in s}
    ple = {e["name"] for e in json.load(open(os.path.join(root, "pleura_segmentation/all_probes_01/video/fold_0.json"), encoding="utf-8"))}
    res["pleura_videos_equal_lungslidingpresent_videos"] = ple == lsp
    res["pleura_videos_also_with_absent"] = len(ple & lsa)
    res["absent_only_videos_not_in_pleura"] = len(lsa - ple)
    # 3) ablines folds
    a7 = json.load(open(os.path.join(root, "ablines/AAAAAAA/video/fold_0.json"), encoding="utf-8"))
    ab = json.load(open(os.path.join(root, "ablines/AAAAAAB/video/fold_0.json"), encoding="utf-8"))
    res["AAAAAAA_subset_of_AAAAAAB"] = {e["name"] for e in a7} <= {e["name"] for e in ab}
    cnt = C(e["name"] for e in ab)
    res["AAAAAAB_videos_listed_twice_(label1_and_2)"] = sorted(k for k, n in cnt.items() if n > 1)
    res["AAAAAAA_label_by_folder"] = {f"{k[0]}|{'+'.join(k[1])}": n for k, n in C(
        (e["label"], tuple(vcat.get(e["name"], []))) for e in a7).items()}
    res["AAAAAAA_devices"] = dict(C(device_of(e["name"]) for e in a7))
    res["AAAAAAB_devices"] = dict(C(device_of(e["name"]) for e in {e["name"]: e for e in ab}.values()))
    t = json.load(open(os.path.join(root, "ablines/t"), encoding="utf-8"))
    ff = json.load(open(os.path.join(root, "ablines/full_filtered_videos_and_frames.json"), encoding="utf-8"))
    norm = lambda L: sorted(json.dumps(e, sort_keys=True) for e in L)
    res["ablines_t_same_entries_as_full_filtered_(order_ignored)"] = norm(t) == norm(ff)
    res["full_filtered_unique_videos"] = len({e["name_cvat"] for e in ff})
    # 4) df_frames_full.csv copies
    full_lines = open(os.path.join(root, "frames_label_full.csv"), encoding="utf-8").read().splitlines()
    for d in ["ablines/AAAAAAA", "ablines/AAAAAAB", "pleura_segmentation/all_probes_01"]:
        lines = [l.split(",", 1)[1] for l in open(os.path.join(root, d, "df_frames_full.csv"), encoding="utf-8").read().splitlines()]
        res[f"{d}/df_frames_full.csv == frames_label_full.csv (minus index col)"] = lines == full_lines
    # 5) with_mask_path: which columns differ inside each duplicated pair
    wmp = read_csv(os.path.join(root, "frames_label_full_with_mask_path.csv"))
    g = DD(list)
    for r in wmp:
        g[(r["name_cvat"], r["frame"])].append(r)
    diff = C()
    for rs in g.values():
        for c in rs[0]:
            if rs[0][c] != rs[1][c]:
                diff[c] += 1
    full_by = {(r["name_cvat"], r["frame"]): r for r in full}
    for k, rs in g.items():
        for c in rs[0]:
            if c not in ("frame_id", "video_id") and rs[0][c] != full_by[k][c]:
                diff["vs_full:" + c] += 1
    res["with_mask_path_differing_columns"] = dict(diff)
    # 6) Hitachi filename suffix codes (clinician hints) and preset
    codes = C()
    for v in n_frames:
        m = re.search(r"_(MSK|Adult-_Abd-U)_\d{4}\s*([^.]*)\.AVI$", v)
        if m:
            codes[f"{m.group(1)}|{m.group(2).strip() or '-'}"] += 1
    res["hitachi_preset_and_suffix"] = dict(codes.most_common())
    res["hitachi_preset_vs_folder"] = {f"{p}|{c}": n for (p, c), n in C(
        ("MSK" if "MSK" in v else "Abd" if "Abd" in v else "?", c) for v in n_frames
        if device_of(v) == "Hitachi" for c in vcat.get(v, ["?"])).most_common()}
    # 7) duplicated polygons and broken usg areas
    key = lambda r: (r["name_cvat"], r["frame"], r["polygon_label"], r["points"])
    cc = C(key(r) for r in fin)
    res["identical_duplicate_polygons"] = [f"{k[0]} frame {k[1]} {k[2]}" for k, n in cc.items() if n > 1]
    bad = []
    for r in full:
        y0, y1, x0, x1 = (float(r[f"frame_usg_area_idx_{i}"]) for i in range(4))
        W, H = None, None
        bad_ = not (y0 < y1 and x0 < x1)
        if bad_ or y1 - y0 < 50:
            bad.append(f"{r['name_cvat']} frame {r['frame']}: {y0},{y1},{x0},{x1}")
    res["suspicious_usg_area_rows"] = bad
    # 8) points annotations (lungpoint etc.) are tiny masks
    res["points_rows"] = dict(C(r["polygon_label"] for r in fin if r["type"] == "points"))
    res["lungpoint_videos"] = sorted({r["name_cvat"] for r in fin if r["polygon_label"] == "lungpoint"})
    R["extras"] = res


def split_stats(R, split, frames, n_frames):
    """Current split (splits/measurement_70_15_15.json): frames / videos / groups per class and subset."""
    sub_of = {e["name"]: e["subset"] for e in split}
    grp_of = {e["name"]: e["group"] for e in split}
    out = {}
    for c in ["_all"] + CLASSES:
        row = {}
        for k in ("train", "val", "test"):
            fr = [(v, f) for (v, f), s in frames.items() if sub_of.get(v) == k and (c == "_all" or c in s)]
            row[k] = dict(frames=len(fr), videos=len({v for v, _ in fr}), groups=len({grp_of[v] for v, _ in fr}))
        out[c] = row
    out["videos_not_in_split_with_polygons"] = sorted({v for v, _ in frames} - set(sub_of))
    out["split_videos_without_polygons"] = sorted(set(sub_of) - {v for v, _ in frames})
    R["split"] = out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/APVV_Lung/revision_8")
    ap.add_argument("--split", default="splits/measurement_70_15_15.json")
    ap.add_argument("--out", required=True, help="JSON report path (outside data/)")
    ap.add_argument("--no-mask-pixels", action="store_true")
    a = ap.parse_args()
    root = a.root
    R = {}
    tree(root, R)
    full, fin, pol = csv_section(root, R)
    videos, frames_per_video, usg_by_frame = pickles(root, R)
    n_frames, size_by_video = disk_section(root, R, videos, frames_per_video)
    cropped_vs_usg(root, R, usg_by_frame)
    vcat = cvat_section(root, R, fin, videos)
    masks_section(root, R, fin, size_by_video, usg_by_frame, not a.no_mask_pixels)
    frames = classes_section(R, fin, videos, n_frames, vcat)
    labelled_videos = {v for v, _ in frames}
    split = json.load(open(a.split, encoding="utf-8"))
    folds_section(root, R, split, {"all_videos": set(n_frames)})
    mmode_section(root, R, split, labelled_videos, vcat, n_frames)
    generated_section(root, R)
    dups = identity_section(R, split, n_frames, labelled_videos)
    duplicate_frames(root, R, dups, n_frames)
    extras_section(root, R, fin, full, frames, vcat, n_frames)
    split_stats(R, split, frames, n_frames)
    R["video_folder_of"] = vcat
    R["frames_per_video"] = n_frames
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, ensure_ascii=False, default=str)
    for k, v in R.items():
        if k in ("video_folder_of", "frames_per_video"):
            continue
        print(f"\n===== {k}")
        print(json.dumps(v, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    sys.exit(main())
