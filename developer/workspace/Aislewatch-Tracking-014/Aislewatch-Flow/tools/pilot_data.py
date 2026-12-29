"""Private data-custodian tools. Never mount the mixed root in training."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import re
import shutil
from zipfile import ZipFile

LEDGER = "24232a2d60e2eb6565fc9a3dd82f695f0d9a47b1513ce94c337cef8a9541def1"
GROUP = ("store_id", "camera_id", "session_id", "parent_id", "event_group", "duplicate_group")
FIELDS = ("video_id", "relative_path", "sha256", *GROUP, "split", "origin", "permission_ref")
DEV = ("train", "val", "calibration")
SEALED = ("test", "shadow")
PARTS = (*DEV, *SEALED, "regression")
BLANK = {"", "unknown", "na", "n/a", "null", "none", "tbd", "-", "?", "pending"}
EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".gif", ".m4v"}
DAY = date.today


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def stream_hash(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1024 * 1024), b""):
        h.update(b)
    return h.hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return stream_hash(f)


def local(root, name):
    root = Path(root).resolve(strict=True)
    rel = PureWindowsPath(name)
    require(bool(name) and not rel.anchor and ".." not in rel.parts and ":" not in name
            and not Path(name).is_absolute(), "Expected a relative file under the local root")
    file = (root/name).resolve(strict=True)
    require(file.is_relative_to(root) and file.is_file(), "File is not local to its root")
    return file


def table(path, fields=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        require(len(names) == len(set(names)) and set(fields).issubset(names),
                "Missing or duplicate CSV column")
        rows = list(reader)
    require(rows, "Empty manifest, no evidence")
    require(all(None not in r and all(isinstance(r[k], str) and r[k].strip() == r[k]
                                       and r[k].casefold() not in BLANK for k in fields)
                for r in rows), "Missing, uncertain or malformed manifest entry")
    return rows


def inventory(prior):
    require(digest(prior) == LEDGER, "Historical ledger changed")
    prior_rows = table(prior, ("source", "source_sha256", "file_sha256", "prior_use"))
    require(len(prior_rows) == 557, "Incomplete historical ledger")
    return prior_rows


def historical(prior, archive, inputs, extra, visual=True):
    """Validate the 524 indexed members plus 2 old clips and 31 screened files."""
    old = inventory(prior)
    by_name = {r["source"]: r for r in old}
    counts = Counter(r["prior_use"] for r in old)
    ids = {r[k] for r in old for k in ("source_sha256", "file_sha256")}
    require(len(by_name) == len(old), "Duplicated reference keys")
    with ZipFile(archive) as z:
        names = z.namelist()
        keys = [n for n in names if n.endswith("Test-Results/Video-Index.csv")]
        require(len(keys) == 1 and len(names) == len(set(names)), "Ambiguous archive index")
        key = keys[0]
        prefix = key.removesuffix("Test-Results/Video-Index.csv")
        records = list(csv.DictReader(io.StringIO(z.read(key).decode("utf-8-sig"))))
        paths = {r["path"] for r in records}
        require(len(records) == len(paths) == 524 and paths == {
            r["source"] for r in old if r["prior_use"] in ("shelf_model_fit", "past_study")
        }, "Archive inventory differs")
        for i, r in enumerate(records):
            item = by_name[r["path"]]
            member = z.getinfo(prefix+r["path"])
            with z.open(member) as f:
                require(member.file_size == int(r["bytes"]) and
                        stream_hash(f) == r["packaged_sha256"] == item["file_sha256"] and
                        r["source_sha256"] == item["source_sha256"] and
                        r["recording"] == item["group_id"], f"Archive mismatch on member {i}")
    external = []
    for r in old:
        if r["source"] in paths:
            continue
        prior_pair = r["prior_use"] == "earlier_replay"
        p = local(extra if prior_pair else inputs, r["source"])
        require(digest(p) == r["file_sha256"] == r["source_sha256"], "External file differs")
        if not prior_pair:
            external.append(p)
    require(len(external) == 31 and len(old)-len(paths)-len(external) == 2,
            "Unexpected external count")
    out = dict(schema=1, ledger_sha256=LEDGER, archive_sha256=digest(archive),
               indexed_members_verified=len(records), external_checked=len(external),
               earlier_checked=2, original_hashes_from_index_only=sum(
                   r["packaged_sha256"] != r["source_sha256"] for r in records),
               datasets=dict(Counter(r["dataset"] for r in records)),
               paired_groups=len({r["recording"] for r in records if r["dataset"]=="RetailAction"}),
               unique_file_hashes=len({x["file_sha256"] for x in old}),
               prior_hashes_excluded=len(ids), prior_files=len(old), prior_use=dict(counts),
               eligible_unseen_test=0, eligible_unseen_shadow=0,
               status="HISTORICAL_ONLY", rights="No new permissions established by this audit")
    if visual:
        strips = [sample(p) for p in external]
        pairs = []
        for i in range(len(strips)):
            for j in range(i):
                result = compare(strips[i], strips[j])
                if result:
                    pairs.append(dict(left=digest(external[i]), right=digest(external[j]), **result))
        out["visual_check"] = dict(scope="31 external candidates against one another only",
                                   comparisons=465, candidate_pairs=pairs,
                                   rule="Quarantine hits including static scene similarities pending review")
    return out


class Components:
    """Edges are shared captures, sites, declared lineage or suspected visual matches."""
    def __init__(self, keys):
        self.p = {k:k for k in keys}

    def root(self, k):
        while k != self.p[k]:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def link(self, a, b):
        a, b = self.root(a), self.root(b)
        self.p[max(a,b)] = min(a,b)

    def groups(self):
        out = defaultdict(list)
        for k in self.p:
            out[self.root(k)].append(k)
        return [sorted(v) for v in out.values()]


def signatures(images):
    """2 Hz samples. Full, centred and off-centre views, two orientations."""
    import cv2
    import numpy as np
    parts = []
    for image in images:
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h,w = g.shape
        require(min(w,h) >= 12, "Frame too small for screening")
        rois = [g]
        for zoom, x, y in ((.875,.5,.5),(.75,.5,.5),(.625,.5,.5),
                           (.75,0,0),(.75,1,0),(.75,0,1),(.75,1,1)):
            top, left = round(h*(1-zoom)*y), round(w*(1-zoom)*x)
            rois.append(g[top:top+round(h*zoom),left:left+round(w*zoom)])
        tile = np.stack([cv2.resize(chip, (16,12), interpolation=cv2.INTER_AREA) for chip in rois])
        parts.append(np.concatenate((tile, tile[:,:,::-1])))
    require(len(parts) >= 3, "Fewer than three visual samples, quarantine")
    vectors = np.stack(parts, axis=1).astype("float32").reshape(len(parts[0]),len(parts),-1)
    vectors -= vectors.mean(2,keepdims=True)
    norms = np.linalg.norm(vectors,axis=2,keepdims=True)
    require((norms[0,:,0] > 8).sum() >= 3, "Uninformative video, quarantine")
    return vectors / np.maximum(norms,1.)


def sample(file):
    import cv2
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(file))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        require(cap.isOpened() and math.isfinite(fps) and fps > 0 and math.isfinite(n) and n > 0,
                "Invalid video or timing, quarantine")
        frames = []
        count = 0
        due = 0
        while cap.grab():
            if count >= due:
                ok, img = cap.retrieve()
                require(ok and img is not None, "Decode failure, quarantine")
                frames.append(cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),
                                         (128,96), interpolation=cv2.INTER_AREA))
                due += max(fps/2, 1)
            count += 1
        require(abs(count-n) <= 1, "Decode truncated or frame count uncertain")
        return signatures(frames)
    finally:
        cap.release()


def compare(a, b):
    """Look for distinct monotone matches with a coherent playback-rate change."""
    import numpy as np
    # Each comparison uses the original crop against transformed versions of its peer.
    # Bound the working similarity matrices on long takes.
    best = None
    for left,right in ((a,b),(b,a)):
        for i in range(0,left.shape[1],60):
            x = left[:,max(0,i-6):i+60,:]
            for j in range(0,right.shape[1],160):
                y = right[0,max(0,j-12):j+160,:]
                corr = (x.reshape(-1,x.shape[2]) @ y.T).reshape(*x.shape[:2],len(y))
                active = np.flatnonzero(((corr >= .83).any(axis=2)).sum(axis=1) >= 3)
                for k in active:
                    m = corr[k]
                    # Search over a small set of trace slopes. Evaluate all offsets in a trace.
                    u,v = np.where(m >= .83)
                    for speed in (.5,2/3,.75,1.,1.25,1.5,2.):
                        dt = v - np.rint(speed*u).astype(int)
                        offsets,votes = np.unique(dt,return_counts=True)
                        if votes.max(initial=0) < 3:
                            continue
                        for delta in offsets[np.argsort(votes)[-4:]]:
                            take = dt == delta
                            if take.sum() < 3 or np.unique(v[take]).size < 3:
                                continue
                            hits = m[u[take],v[take]]
                            score = float(hits.mean())
                            rank = (min(8,len(hits)), score)
                            if best is None or rank > best[0]:
                                best = rank,dict(hits=len(hits),mean_correlation=round(score,5),
                                                 mirror=bool(k>=8),crop_variant=int(k%8),
                                                 sample_rate_ratio=round(speed,4))
                            if len(hits) >= 5 and score >= .97:
                                return best[1]
    return best[1] if best else None


def validate(rows, prior_rows, media):
    """Require all lineage declarations before sampling a single frame."""
    require(bool(rows), "No input files")
    ids, seen = set(), set()
    blocked = {r[k] for r in prior_rows for k in ("source_sha256", "file_sha256")}
    for i,r in enumerate(rows, 2):
        require(all(isinstance(r.get(k),str) and r[k].strip()==r[k]
                    and r[k].casefold() not in BLANK for k in FIELDS),
                f"Missing lineage or permission on row {i}")
        for field in (*GROUP,"video_id","permission_ref"):
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", r[field]),
                    f"Invalid opaque identifier on row {i}")
        require(r["video_id"].casefold() not in ids, "Repeated video ID")
        ids.add(r["video_id"].casefold())
        require(r["split"] in PARTS and r["origin"] in ("real","staged","synthetic"),
                "Unknown partition or origin")
        require(r["split"] not in SEALED or r["origin"] == "real", "Reserved footage must be real")
        h = r["sha256"]
        require(re.fullmatch("[a-f0-9]{64}",h) and h not in seen,
                "Invalid or repeated source hash, retain one source only")
        seen.add(h)
        require(h not in blocked or r["split"] == "regression",
                "Previously seen recording outside regression")
        file = local(media,r["relative_path"])
        require(file.suffix.lower() in EXT and digest(file)==h, "Invalid media or bytes differ")
    groups = Components(r["video_id"] for r in rows)
    video_ids = {r["video_id"].casefold(): r["video_id"] for r in rows}
    roots = {}
    for r in rows:
        # A derived recording may name a parent video rather than repeating
        # the original's own capture key. Join both forms of lineage.
        parent = video_ids.get(r["parent_id"].casefold())
        if parent:
            groups.link(r["video_id"],parent)
        for k in (*GROUP, "take_group", "derivative_group"):
            if k not in r:
                continue
            require(isinstance(r[k],str) and r[k].strip() == r[k]
                    and r[k].casefold() not in BLANK, "Missing optional group value")
            key = k, r[k].casefold()
            groups.link(r["video_id"],roots.setdefault(key,r["video_id"]))
    parts = {r["video_id"]:r["split"] for r in rows}
    require(all(len({parts[v] for v in g})==1 for g in groups.groups()),
            "Store, session, camera, capture, take, event or duplicate family crosses splits")
    return groups


def authorize(rows, file):
    """Bind a local operator's review to actual receipt bytes and source bytes."""
    file = Path(file)
    data = json.loads(file.read_text(encoding="utf-8-sig"))
    require(data.get("schema")==1 and isinstance(data.get("approvals"),dict), "Unknown permissions schema")
    reviewed = set()
    for r in rows:
        key = r["permission_ref"]
        p = data["approvals"].get(key)
        require(isinstance(p,dict) and p.get("approved") is True and
                isinstance(p.get("reviewer"),str) and p["reviewer"].strip().casefold() not in BLANK,
                "Missing rights review")
        if key not in reviewed:
            record = local(file.parent,p["receipt"])
            require(record!=file.resolve() and record.suffix.lower() not in EXT
                    and record.stat().st_size and digest(record)==p.get("receipt_sha256"),
                    "Missing or changed receipt")
            require(date.fromisoformat(p["reviewed_on"]) <= DAY() <= date.fromisoformat(p["valid_through"]),
                    "Approval outside validity interval")
            reviewed.add(key)
        require(isinstance(p.get("hashes"),list) and r["sha256"] in p["hashes"]
                and isinstance(p.get("splits"),list) and r["split"] in p["splits"],
                "Source or purpose not covered by approval")
        purpose = "commercial_training" if r["split"]=="train" else "commercial_evaluation"
        require(p.get(purpose) is True and p.get("processing") is True,
                "Permission lacks the required commercial purpose or local processing")
        if r["split"]=="shadow":
            require(p.get("silent_pilot") is True, "Separate silent pilot permission required")


def grouped_plan(rows, components, seconds, seed=1501):
    """Suggest a whole-component DEV split only, preserving prior reservations."""
    import random
    rng = random.Random(seed)
    lookup = {r["video_id"]:r for r in rows}
    groups = []
    for g in components.groups():
        split = {lookup[k]["split"] for k in g}
        if not split.issubset(DEV):
            require(len(split)==1, "Conflict with a reserved site")
            continue
        weight = sum(float(seconds[k]) for k in g)
        require(math.isfinite(weight) and weight>0, "Need positive development exposure")
        groups.append((g,weight))
    require(len(groups)>=3, "Fewer than three independent development groups, use exploratory folds only")
    rng.shuffle(groups)
    groups.sort(key=lambda pair:-pair[1])
    totals = dict.fromkeys(DEV,0.)
    assigned = {}
    size = sum(w for _,w in groups)
    targets = dict(zip(DEV,(.70,.15,.15)))
    for index,(g,w) in enumerate(groups):
        missing = [k for k in DEV if not totals[k]]
        options = missing if len(groups)-index == len(missing) else DEV
        target = max(options, key=lambda k:targets[k]*size - totals[k])
        totals[target] += w
        assigned.update(dict.fromkeys(g,target))
    return dict(dev_only=assigned, exposure_s=totals,seed=seed)


def audit(manifest,media,permissions,prior,history=None,export=None):
    """Run under an independent custodian before any development access."""
    old = inventory(prior)
    rows = table(manifest,FIELDS)
    bindings = dict(manifest=digest(manifest),permissions=digest(permissions),
                    prior=digest(prior),screen=digest(__file__))
    authorize(rows, permissions)
    groups = validate(rows,old,media)
    label = {r["video_id"]:r["split"] for r in rows}
    by_id = {r["video_id"]:r for r in rows}
    pairs, flagged = [],set()
    features = {k:sample(local(media,r["relative_path"])) for k,r in by_id.items()}
    rates = {k:v.shape[1]/2 for k,v in features.items()}
    ids = list(label)
    for i,k in enumerate(ids):
        for l in ids[:i]:
            found = compare(features[k],features[l])
            if found:
                groups.link(k,l)
                declared = by_id[k]["duplicate_group"].casefold()==by_id[l]["duplicate_group"].casefold()
                pairs.append(dict(a=k,b=l,declared=declared,**found))
                if not declared or label[k]!=label[l]:
                    flagged.update([k,l])
    needed = {r["file_sha256"] for r in old}
    matched = set()
    if history:
        # A visual match to historical material can never be cleared into a sealed split.
        for file in Path(history).rglob("*"):
            if not file.is_file() or file.suffix.lower() not in EXT:
                continue
            source = digest(file)
            if source not in needed or source in matched:
                continue
            strip = sample(file)
            matched.add(source)
            for k,feat in features.items():
                if label[k]=="regression":
                    continue
                found = compare(strip,feat)
                if found:
                    flagged.add(k)
                    pairs.append(dict(a=k,previous_hash=source,**found))
    quarantine = sorted(k for g in groups.groups() if flagged.intersection(g) for k in g)
    counts = Counter(label.values())
    missing = sorted(set((*DEV,*SEALED)) - set(counts))
    complete = matched == needed
    status = ("QUARANTINE" if quarantine else "INCOMPLETE" if missing or not complete
              else "AWAITING_INDEPENDENT_REVIEW")
    result = dict(schema=1,bindings=bindings,status=status,counts=dict(counts),missing=missing,
                  prior_visual_missing=len(needed-matched), pairs=pairs,quarantine=quarantine,
                  groups=groups.groups(), release_eligible=False,
                  stores={p:len({r["store_id"].casefold() for r in rows if r["split"]==p}) for p in PARTS})
    if not quarantine and sum(label[g[0]] in DEV for g in groups.groups()) >= 3:
        result["development_plan"] = grouped_plan(rows,groups,rates)
    if export:
        require(not quarantine and complete and not missing,
                "Export blocked pending prior screen, reservations, development groups or quarantine")
        output = Path(export).resolve()
        root = Path(media).resolve()
        require(not output.is_relative_to(root) and not root.is_relative_to(output),
                "Export must be disjoint from private data")
        output.mkdir(mode=0o700,exist_ok=False)
        private = []
        for r in rows:
            if r["split"] not in DEV:
                continue
            src = local(root,r["relative_path"])
            dst = output/(r["sha256"]+src.suffix.lower())
            with dst.open("xb") as dest, src.open("rb") as stream:
                shutil.copyfileobj(stream,dest)
            require(digest(dst)==r["sha256"],"Source changed during export")
            private.append(dict(video_id=r["video_id"], split=r["split"],
                                relative_path=dst.name,sha256=r["sha256"]))
        with (output/"dev.csv").open("x",newline="",encoding="utf8") as f:
            w = csv.DictWriter(f,fieldnames=list(private[0]))
            w.writeheader()
            w.writerows(private)
        result["development_export_sha256"] = digest(output/"dev.csv")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for action, options in (("historical",("archive","inputs","extra")),("audit",("manifest","media","permissions"))):
        child = sub.add_parser(action)
        for name in ("prior","out",*options):
            child.add_argument("--"+name,required=True,type=Path)
        if action=="audit":
            child.add_argument("--history",type=Path)
            child.add_argument("--export",type=Path)
    args = vars(p.parse_args())
    out = args.pop("out")
    require(not out.exists(), "Choose a new output file")
    cmd = args.pop("action")
    result = (historical if cmd=="historical" else audit)(**args)
    with out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result["status"])
    return 2 if result["status"] in ("QUARANTINE","INCOMPLETE") else 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, csv.Error) as error:
        raise SystemExit("BLOCKED: "+str(error))
