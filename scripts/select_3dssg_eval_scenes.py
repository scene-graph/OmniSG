"""Pre-register 3DSSG (3RScan) evaluation scenes BEFORE any pipeline run.

Pool   : 3RScan *reference* scans of the official validation split that have 3DSSG
         (subset, 160 classes) validation annotations.
Room   : inferred from annotated object classes (no room type in 3RScan metadata),
         using the same five room types as the ScanNet++ eval set.
Choice : per room type, shuffle the candidates with seed 42; first = eval, second = reserve.
Excluded: scans already touched during development (passed via --exclude).

Usage: python -I scripts/select_3dssg_eval_scenes.py --meta <3RScan.json> \
         --rel <relationships_validation.json> --out data/splits/3dssg_scenes_seed42.csv
"""
import argparse
import csv
import json
import random

# order matters: first match wins (a bathroom with a towel rack must not become a kitchen, etc.)
ROOM_RULES = [
    ("bathroom", {"toilet", "bathtub", "shower", "sink"}, {"toilet", "bathtub", "shower"}),
    ("kitchen", {"stove", "oven", "kitchen cabinet", "kitchen counter", "refrigerator", "microwave"},
     {"stove", "oven", "kitchen cabinet", "kitchen counter"}),
    ("bedroom", {"bed", "nightstand", "wardrobe"}, {"bed"}),
    ("office", {"desk", "office chair", "computer", "monitor", "printer"}, {"desk", "office chair"}),
    ("living room", {"sofa", "couch", "coffee table", "tv", "armchair"}, {"sofa", "couch", "coffee table"}),
]


def room_type(labels):
    for name, _cues, required in ROOM_RULES:
        if labels & required:
            return name
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--rel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()

    meta = json.load(open(a.meta))
    val_refs = {m["reference"] for m in meta if m.get("type") == "validation"}
    scans = json.load(open(a.rel))["scans"]
    # the subset file splits each scan into several ~9-object sub-graphs ("split"): merge them
    objs, rels = {}, {}
    for s in scans:
        sid = s["scan"]
        if sid not in val_refs or sid in a.exclude:
            continue
        objs.setdefault(sid, {}).update(s.get("objects", {}))
        rels.setdefault(sid, set()).update(tuple(r) for r in s.get("relationships", []))
    info = {}
    for sid, o in objs.items():
        labels = {str(v).lower() for v in o.values()}
        info[sid] = {"labels": labels, "n_obj": len(o), "n_rel": len(rels[sid]),
                     "room": room_type(labels)}

    rng = random.Random(a.seed)
    rows = []
    for order, (room, _c, _r) in enumerate(ROOM_RULES, 1):
        cands = sorted(k for k, v in info.items() if v["room"] == room and v["n_rel"] > 0)
        rng.shuffle(cands)
        print(f"{room}: {len(cands)} candidates")
        if not cands:
            continue
        e, r = cands[0], (cands[1] if len(cands) > 1 else "")
        rows.append({"role": "eval", "annotation_order": order, "scene_type": room, "scan_id": e,
                     "reserve_id": r, "gt_objects": info[e]["n_obj"], "gt_relationships": info[e]["n_rel"]})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(open(a.out).read())


if __name__ == "__main__":
    main()
