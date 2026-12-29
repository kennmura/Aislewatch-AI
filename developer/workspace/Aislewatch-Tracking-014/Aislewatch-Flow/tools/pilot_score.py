"""Aislewatch offline item-level evaluator, schema version 1.

Input is persisted automatic output and a separate, locked encounter inventory.
No video, training code or access to a camera is needed. See docs/PILOT-SCORING.md.
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
import argparse
import json
import math


THRESHOLD = 0.30
TOLERANCE_S = 1.0
SEED = 20261228
REPLICATES = 10000
DESTINATIONS = ("same_shelf", "other_shelf", "basket", "cart")
RELEASE_GROUPS = (*DESTINATIONS, "basket_cart")
VALID_DEST = (*DESTINATIONS, "held", "unresolved", "unclear")
STRATA = ("store_id", "camera_id", "lighting", "crowd", "product_size", "occlusion")
TRUTH = ("yes", "no", "uncertain")
SCORING = ("pickup", "staff")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ident(row, key):
    value = row.get(key)
    require(isinstance(value, str) and value.strip() == value and value and
            value.lower() not in ("?", "unknown", "n/a", "none", "tbd"), "Invalid " + key)
    return value


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def vector(rows, key):
    require(isinstance(rows, list), "Expected list of " + key)
    result = {}
    for row in rows:
        require(isinstance(row, dict), "Invalid record in " + key)
        name = ident(row, key)
        require(name not in result, "Duplicate " + key)
        result[name] = row
    return result


def ratio(hits, total):
    return hits / total if total else None


def wilson(hits, total):
    """Separate one-sided 95% Wilson limits. Does not assume a missing class is perfect."""
    require(type(hits) is int and type(total) is int and 0 <= hits <= total, "Invalid counts")
    if total == 0:
        return None, None
    z = NormalDist().inv_cdf(.95)
    p = hits / total
    den = 1 + z*z/total
    mid = (p + z*z/(2*total)) / den
    rad = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / den
    return 0.0 if hits == 0 else max(0.0, mid-rad), 1.0 if hits == total else min(1.0, mid+rad)


def binary(tp, fn, fp, tn):
    """No rounding before a threshold check. Missing denominators stay undefined."""
    require(all(type(n) is int and n >= 0 for n in (tp, fn, fp, tn)), "Invalid confusion matrix")
    pos, neg = tp+fn, fp+tn
    n = pos + neg
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, positives=pos, negatives=neg, total=n,
                accuracy=ratio(tp+tn, n), recall=ratio(tp, pos), fpr=ratio(fp, neg),
                balanced_accuracy=(tp/pos + tn/neg) / 2 if pos and neg else None,
                precision=ratio(tp, tp+fp), false_share=ratio(fp, tp+fp),
                point_pass=bool(pos and neg and 5*(tp+tn) >= 4*n and 5*tp >= 4*pos and 20*fp < neg),
                wilson=dict(accuracy_lower=wilson(tp+tn, n)[0], recall_lower=wilson(tp, pos)[0],
                            fpr_upper=wilson(fp, neg)[1]))


def _point(v, start, end):
    require(isinstance(v, (list, tuple)) and len(v) == 5 and all(number(x) for x in v), "Invalid point")
    t, x, y, w, h = v
    require(start <= t <= end and 0 <= x and 0 <= y and w > 0 and h > 0 and
            x+w <= 1.000001 and y+h <= 1.000001, "Point outside time or original frame")
    return v


def iou(a, b):
    """Intersection over union of normalized xywh boxes without timestamps."""
    x, y, w, h = a
    X, Y, W, H = b
    overlap = max(0, min(x+w, X+W)-max(x, X)) * max(0, min(y+h, Y+H)-max(y, Y))
    return overlap / (w*h + W*H - overlap)


def _views(row, trial, truth):
    # A synchronized encounter has one item ID and one track ID even with several cameras.
    views = row.get("views", [row])
    require(isinstance(views, list) and views, "No camera view")
    out = {}
    start, end = trial["start_s"], trial["end_s"]
    for view in views:
        name = ident(view, "video_id")
        require(name not in out, "Repeated camera for same item")
        if trial.get("video_ids") is not None:
            require(isinstance(trial["video_ids"],list), "Invalid camera inventory")
            require(name in trial["video_ids"], "Invalid camera")
        points = [_point(p, start, end) for p in view.get("points", [])]
        require(all(b[0] > a[0] for a, b in zip(points, points[1:])), "Unordered points")
        def anchor(phase, key, default):
            if view.get(phase) is not None:
                return _point(view[phase], start, end)
            if key and view.get(key) is not None:
                t = view[key]
                require(number(t) and start <= t <= end, "Invalid anchor time")
                if points:
                    nearest = min(points, key=lambda p: abs(p[0]-t))
                    # A box is never propagated through a gap.
                    return nearest if abs(nearest[0]-t) <= 1e-6 else None
                return None
            return default
        s = anchor("separation", "pickup_s", points[0] if points and not truth else None)
        c = anchor("carry", None, None)
        r = anchor("release", "release_s", None)
        if truth:
            require(s is not None and c is not None, "Missing separation or carry anchor")
        if s is not None and r is not None:
            require(r[0] > s[0], "Release must follow separation")
        if s is not None and c is not None:
            require(c[0] > s[0], "Carry must follow separation")
        if r is not None and c is not None:
            require(r[0] > c[0], "Release must follow carry")
        out[name] = (s, [c] if c is not None else points, r)
    return out


def _overlap(a, b):
    if a is None or b is None or abs(a[0]-b[0]) > TOLERANCE_S:
        return 0.0
    return iou(a[1:], b[1:])


def _edge(item, track):
    if item["source_zone"] != track["source_zone"]:
        return None
    candidates = []
    for camera in sorted(set(item["_views"]) & set(track["_views"])):
        sep, (carry,), rel = item["_views"][camera]
        s, path, r = track["_views"][camera]
        a = _overlap(sep, s)
        if a < THRESHOLD:
            continue
        # Select by pickup evidence only. Neither a guessed release nor an alert
        # may improve association to a labeled item later in the sequence.
        eligible = [p for p in path if p[0] > s[0] and (r is None or p[0] < r[0])]
        if not eligible:
            continue
        c = max(eligible, key=lambda p: (_overlap(carry, p), -abs(p[0]-carry[0])))
        b = _overlap(carry, c)
        if b < THRESHOLD:
            continue
        candidates.append(dict(video_id=camera, separation_iou=a, carry_iou=b,
                               separation_s=s[0], carry_s=c[0], release_iou=_overlap(rel, r),
                               quality=(a+b)/2))
    return max(candidates, key=lambda v: v["quality"]) if candidates else None


def _assignment(edges, n, m):
    """Exact rectangular Hungarian assignment with unmatched columns.

    First maximize valid match count, then total pickup quality. A private dummy
    per row permits unmatched items, so impossible pairs can never be forced.
    """
    if not edges:
        return {}
    cols = m+n
    u, v = [0.]*(n+1), [0.]*(cols+1)
    owner, via = [0]*(cols+1), [0]*(cols+1)
    for row in range(1, n+1):
        owner[0] = row
        j = 0
        used, best = [False]*(cols+1), [math.inf]*(cols+1)
        while owner[j]:
            used[j] = True
            i = owner[j]
            step = math.inf
            for k in range(1, cols+1):
                if used[k]:
                    continue
                edge = edges.get((i-1, k-1))
                cost = -(n+1+edge["quality"]) if edge else (1 if k <= m else 0)
                d = cost - u[i] - v[k]
                if d < best[k]:
                    best[k], via[k] = d, j
                if best[k] < step:
                    step, next_j = best[k], k
            for k in range(cols+1):
                if used[k]:
                    u[owner[k]] += step
                    v[k] -= step
                else:
                    best[k] -= step
            j = next_j
        while j:
            owner[j] = owner[via[j]]
            j = via[j]
    return {owner[j]-1: j-1 for j in range(1, m+1) if owner[j]}


def _classification(truth, hit, emitted):
    if truth == "uncertain":
        return "uncertain"
    if truth == "yes":
        return "tp" if hit else "fn"
    return "fp" if emitted else "tn"


def _strict_labels(t):
    require(t.get("origin") == "real" and t.get("active") is True,
            "Blind evaluation requires real active encounters")
    a, b = ident(t, "annotator_a"), ident(t, "annotator_b")
    require(a.casefold() != b.casefold(), "Reviewers must differ")
    require(type(t.get("agreement")) is bool, "Missing agreement")
    if not t["agreement"]:
        require(ident(t, "adjudicator").casefold() not in (a.casefold(), b.casefold()),
                "Disagreement requires a third reviewer")
    ident(t, "version")
    for field in STRATA:
        ident(t, field)
    if "uncertain" in (t["pickup_truth"], t["exception_truth"]):
        ident(t, "exclusion_reason")


def _trial(t, p, strict):
    require(p.get("status") == "ok", "Incomplete processing for " + t["trial_id"])
    require(t.get("pickup_truth") in TRUTH and t.get("exception_truth") in TRUTH, "Missing truth")
    if strict:
        _strict_labels(t)
    items = vector(t.get("items"), "item_id")
    tracks = vector(p.get("tracks"), "track_id")
    alerts = vector(p.get("alerts"), "decision_id")
    actual, proposed = [], []
    for source, target, truth in ((items, actual, True), (tracks, proposed, False)):
        for key, row in sorted(source.items()):
            ident(row, "source_zone")
            require(row.get("destination", "unresolved") in VALID_DEST, "Unknown destination")
            obj = dict(row, _views=_views(row, t, truth))
            if truth:
                require(type(row.get("visible")) is bool and type(row.get("exception")) is bool,
                        "Label visible and exception explicitly")
                if row["visible"]:
                    require(row.get("destination") in DESTINATIONS and
                            any(v[2] is not None for v in obj["_views"].values()), "Visible release missing")
                    if strict:
                        ident(row, "release_zone")
                if row["exception"] and (strict or "exception_s" in row):
                    x = row.get("exception_s")
                    require(number(x) and t["start_s"] <= x <= t["end_s"], "Missing exception time")
            target.append(obj)
    required = {i for i, r in enumerate(actual) if r["exception"]}
    require(t["pickup_truth"] == "uncertain" or bool(actual) == (t["pickup_truth"] == "yes"),
            "Pickup labels and items disagree")
    require(t["exception_truth"] == "uncertain" or bool(required) == (t["exception_truth"] == "yes"),
            "Staff labels and items disagree")
    edges = {}
    for i, item in enumerate(actual):
        for j, track in enumerate(proposed):
            e = _edge(item, track)
            if e is not None:
                edges[i, j] = e
    matched = _assignment(edges, len(actual), len(proposed))
    inverse = {proposed[j]["track_id"]: i for i, j in matched.items()}
    confirmed, ledger = set(), []
    for alert in alerts.values():
        keys = alert.get("track_ids")
        require(isinstance(keys, list) and all(k in tracks for k in keys) and len(keys) == len(set(keys)),
                "Invalid alert tracks")
        when = alert.get("time_s")
        if strict or when is not None:
            require(number(when) and t["start_s"] <= when <= t["end_s"], "Invalid alert event time")
        good = set()
        for k in keys:
            i = inverse.get(k)
            if i not in required:
                continue
            boundary = actual[i].get("exception_s")
            if boundary is None or (when is not None and abs(when-boundary) <= TOLERANCE_S):
                good.add(i)
        confirmed |= good
        ledger.append(dict(decision_id=alert["decision_id"], trial_id=t["trial_id"],
                           track_ids=keys, matched_items=[actual[i]["item_id"] for i in sorted(good)],
                           useful=False))
    pickup = _classification(t["pickup_truth"], len(matched) == len(actual), bool(tracks))
    staff = _classification(t["exception_truth"], required <= confirmed, bool(alerts))
    if staff == "tp":
        # One encounter can yield at most one useful review, even with reminders.
        next(a for a in ledger if a["matched_items"])["useful"] = True
    details = []
    for i, item in enumerate(actual):
        j = matched.get(i)
        track = proposed[j] if j is not None else {}
        match = edges.get((i, j), {})
        correct = bool(item["visible"] and match.get("release_iou", 0) >= THRESHOLD and
                       track.get("destination") == item["destination"] and
                       (not item.get("release_zone") or item["release_zone"] == track.get("release_zone")))
        details.append(dict(trial_id=t["trial_id"], item_id=item["item_id"], track_id=track.get("track_id"),
                            match=match, picked=j is not None, required_staff=i in required, alerted=i in confirmed,
                            destination=item.get("destination", "unresolved"), visible=item["visible"],
                            predicted=track.get("destination", "unresolved"), correct=correct))
    closures = {k: r["destination"] for k,r in tracks.items() if r.get("destination") in DESTINATIONS}
    unsupported = sorted(set(closures) - {i["track_id"] for i in details if i["correct"]})
    return dict(trial_id=t["trial_id"], session_id=t["session_id"], event_group=t["event_group"],
                closures=closures, unsupported_closures=unsupported,
                **{k:t.get(k, "unrecorded") for k in STRATA}, pickup=pickup, staff=staff,
                pickup_emitted=bool(tracks), staff_emitted=bool(alerts), extra_tracks=sorted(set(tracks)-set(inverse)),
                items=details, alerts=ledger)



def _compact(rows):
    stats = {}
    for key in SCORING:
        counts = Counter(r[key] for r in rows)
        b = binary(*(counts[k] for k in ("tp", "fn", "fp", "tn")))
        unknown = counts["uncertain"]
        b.update(uncertain=unknown, coverage=ratio(b["total"], len(rows)))
        # The pessimistic label is always the opposite of the model's answer.
        extra_fp = sum(r[key] == "uncertain" and r[key+"_emitted"] for r in rows)
        b["worst_case"] = binary(b["tp"], b["fn"] + unknown-extra_fp, b["fp"] + extra_fp, b["tn"])
        stats[key] = b
    stats["destinations"] = {}
    for group in RELEASE_GROUPS:
        choices = ("basket", "cart") if group == "basket_cart" else (group,)
        items = [i for r in rows for i in r["items"] if i["visible"] and i["destination"] in choices]
        total, hits = len(items), sum(i["correct"] for i in items)
        stats["destinations"][group] = dict(correct=hits, total=total, success=ratio(hits, total),
                                           wilson_lower=wilson(hits, total)[0])
    closed = sum(len(r["closures"]) for r in rows)
    unsupported = sum(len(r["unsupported_closures"]) for r in rows)
    known = sum(i["visible"] for r in rows for i in r["items"])
    stats["closures"] = dict(proposed=closed, unsupported=unsupported, visible_placements=known,
                             unsupported_per_100_placements=ratio(100*unsupported, known))
    return stats


def _cluster(rows, replicates, seed):
    """Resample stores then resample whole sessions within every selected store."""
    import numpy as np
    nested = defaultdict(lambda: defaultdict(list))
    for row in rows:
        nested[row["store_id"]][row["session_id"]].append(row)
    names = [f"{k}.{v}" for k in SCORING for v in ("accuracy_lower", "recall_lower", "fpr_upper")]
    names += [f"{g}.success_lower" for g in RELEASE_GROUPS]
    groups = []
    for store in sorted(nested):
        matrix = []
        for session in sorted(nested[store]):
            b = _compact(nested[store][session])
            line = []
            for key in SCORING:
                a = b[key]
                line.extend(((a["tp"]+a["tn"], a["total"]), (a["tp"], a["positives"]), (a["fp"], a["negatives"])))
            line.extend((b["destinations"][g]["correct"], b["destinations"][g]["total"]) for g in RELEASE_GROUPS)
            matrix.append(line)
        groups.append(np.array(matrix, dtype=np.int64))
    result = {"seed": seed, "replicates": replicates, "stores": len(groups),
              "sessions": sum(map(len, groups)), "limits": {}, "empty_replicates": {}}
    if len(groups) < 2 or not replicates:
        return result
    rng = np.random.default_rng(seed)
    samples = np.zeros((replicates, len(names), 2), dtype=np.int64)
    # Session counts may differ by store. Duplicate store draws get independent draws.
    for start in range(0, replicates, 128):
        block = samples[start:start+128]
        picked = rng.integers(len(groups), size=(len(block), len(groups)))
        for i, matrix in enumerate(groups):
            ix = np.where(picked == i)[0]
            if not len(ix):
                continue
            # Use count vectors to avoid expanding many copies of large sessions.
            weights = rng.multinomial(len(matrix), np.full(len(matrix), 1/len(matrix)), size=len(ix))
            totals = weights @ matrix.reshape(len(matrix), -1)
            np.add.at(block, ix, totals.reshape(len(ix), len(names), 2))
    for j, name in enumerate(names):
        a, n = samples[:, j, 0], samples[:, j, 1]
        upper = name.endswith("_upper")
        result["empty_replicates"][name] = int(np.sum(n == 0))
        if np.any(n):
            rates = np.divide(a, n, out=np.full(replicates, float(upper)), where=n != 0)
            result["limits"][name] = float(np.quantile(rates, .95 if upper else .05,
                                                       method="higher" if upper else "lower"))
    return result


def _exposure(exposure, observed):
    intervals = defaultdict(list)
    days = set()
    monitored = scheduled = 0.
    outside = []
    for line in exposure or []:
        store, cam = ident(line, "store_id"), ident(line, "camera_id")
        require(store in observed, "Exposure outside evaluated stores")
        days.add((store, ident(line, "staffed_day")))
        a, b, u = (line.get(k) for k in ("start_s", "end_s", "usable_s"))
        require(all(number(x) for x in (a, b, u)) and b > a and 0 <= u <= b-a, "Invalid shift")
        intervals[store, cam].append((a,b))
        scheduled += b-a
        monitored += u
        for alert in line.get("outside_alerts", []):
            outside.append(dict(decision_id=ident(alert, "decision_id"), trial_id=None, useful=False,
                                store_id=store, camera_id=cam, staffed_day=line["staffed_day"]))
    for segments in intervals.values():
        segments.sort()
        require(all(b[0] >= a[1] for a, b in zip(segments, segments[1:])), "Overlapping camera exposure")
    return dict(camera_hours=monitored/3600, scheduled_hours=scheduled/3600, staffed_days=len(days),
                usable_fraction=ratio(monitored, scheduled)), outside


def score_soak(intervals, deliveries, *, load):
    """Numerical checks on a scheduled, same-machine local delivery soak.

    Intervals are consecutive and cover all claimed cameras together. A gap
    in *usable* coverage stays in the denominator. An unlogged time gap or
    missing decision invalidates the run. Times use the same monotonic clock.
    """
    require(type(load) is int and load > 0 and intervals, "Expected a scheduled load")
    last = start = None
    scheduled = usable = 0.
    lost = restarts = peak = 0
    expected = set()
    for i in intervals:
        a, b = i.get("start_s"), i.get("end_s")
        require(number(a) and number(b) and b > a and (last is None or a == last),
                "Overlapping or missing soak intervals")
        if start is None:
            start = a
        last = b
        require(i.get("load") == load, "Soak load changed")
        seconds = i.get("usable_camera_s")
        require(number(seconds) and 0 <= seconds <= (b-a)*load, "Invalid usable exposure")
        scheduled += (b-a)*load
        usable += seconds
        for key in ("clips_lost", "restarts", "peak_memory_bytes"):
            require(type(i.get(key)) is int and i[key] >= 0, "Missing soak telemetry")
        lost += i["clips_lost"]
        restarts += i["restarts"]
        peak = max(peak, i["peak_memory_bytes"])
        require(isinstance(i.get("decision_ids"), list), "Expected decision inventory")
        for k in i["decision_ids"]:
            require(isinstance(k, str) and k and k not in expected, "Duplicate decision")
            expected.add(k)
    observed = vector(deliveries, "decision_id")
    require(observed.keys() == expected, "Missing or extra delivered decisions")
    lags, latencies, elapsed = [], [], []
    for row in deliveries:
        a,b,c = (row.get(k) for k in ("event_s", "decision_s", "screen_s"))
        require(all(number(x) for x in (a,b,c)) and start <= a <= b <= last and b <= c,
                "Invalid or undelivered screen timestamp")
        lags.append(b-a)
        latencies.append(c-b)
        elapsed.append(c-a)
    def p95(values):
        return sorted(values)[math.ceil(.95*len(values))-1] if values else None
    coverage = usable/scheduled
    latency = p95(latencies)
    gates = dict(duration=last-start >= 72*3600, coverage=coverage >= .995,
                 latency=latency is not None and latency <= 5, no_clip_loss=lost == 0)
    return dict(load=load, elapsed_hours=(last-start)/3600, scheduled_camera_hours=scheduled/3600,
                usable_camera_hours=usable/3600, coverage=coverage, decisions=len(deliveries),
                processing_lag_p95_s=p95(lags), decision_to_review_p95_s=latency,
                event_to_review_p95_s=p95(elapsed), clips_lost=lost, restarts=restarts, peak_memory_bytes=peak,
                gates=gates, numeric_pass=all(gates.values()), release_authorized=False)


def evaluate(trials, predictions, *, partition="development", exposure=None, replicates=REPLICATES, seed=SEED, outside_alerts=None):
    """Return numeric screens and all ledgers for one mode, protocol and split."""
    require(partition in ("development","train","val","calibration","regression","test","shadow"),
            "Invalid partition")
    strict = partition in ("test", "shadow")
    require(type(replicates) is int and replicates >= 0 and
            (not strict or (replicates == REPLICATES and seed == SEED)), "Invalid replication plan")
    truth, outputs = vector(trials, "trial_id"), vector(predictions, "trial_id")
    require(truth and truth.keys() == outputs.keys(), "Missing, extra or empty trial inventory")
    vector(trials, "event_group")
    modes = {(ident(t, "mode"), ident(t, "protocol")) for t in trials}
    require(len(modes) == 1, "Do not pool modes or protocols")
    mode, protocol = next(iter(modes))
    owners, spans, rows = {}, defaultdict(list), []
    for trial_id, t in truth.items():
        store, session = ident(t, "store_id"), ident(t, "session_id")
        require(owners.setdefault(session, store) == store, "Repeated session in another store")
        a, b = t.get("start_s"), t.get("end_s")
        require(number(a) and number(b) and 0 <= a < b, "Invalid trial time")
        spans[session].append((a,b))
        rows.append(_trial(t, outputs[trial_id], strict))
    for windows in spans.values():
        windows.sort()
        require(all(y[0] >= x[1] for x,y in zip(windows, windows[1:])), "Overlapping trials")
    stats = _compact(rows)
    groups = {}
    for key in STRATA:
        values = defaultdict(list)
        for row in rows:
            values[row[key]].append(row)
        groups[key] = {k:_compact(v) for k,v in values.items()}
    stores = groups["store_id"]
    cluster = _cluster(rows, replicates, seed)
    gates, deficits = {}, {"stores": max(0, 5-len(stores)), "sessions": max(0, 20-len(owners))}
    gates["stores_and_sessions"] = len(stores) >= 5 and len(owners) >= 20
    for key in SCORING:
        b = stats[key]
        b["conservative"] = {}
        for name, w in b["wilson"].items():
            value = cluster["limits"].get(key+"."+name)
            upper = name.endswith("upper")
            conservative = (max if upper else min)(w, value) if w is not None and value is not None else None
            b["conservative"][name] = conservative
            gates[key+"."+name] = conservative is not None and (conservative < .05 if upper else conservative >= .8)
        gates[key+".point"] = b["point_pass"]
        for cls, minimum in (("positives", 200), ("negatives", 500)):
            name = key+"."+cls
            deficits[name] = max(0, minimum-b[cls])
            gates[name] = not deficits[name]
            gates[name+".distribution"] = bool(b[cls] and
                all(10*x[key][cls] <= 3*b[cls] for x in stores.values()))
    for name, value in stats["destinations"].items():
        limit = cluster["limits"].get(name+".success_lower")
        value["conservative_lower"] = min(value["wilson_lower"], limit) if limit is not None else None
        if name not in ("basket", "cart"):
            deficits[name] = max(0, 100-value["total"])
            gates[name+".placements"] = not deficits[name]
            gates[name+".success"] = limit is not None and value["conservative_lower"] >= .80
        else:
            value["claim_supported_numerically"] = limit is not None and value["conservative_lower"] >= .8
    workload, outside = _exposure(exposure, set(stores))
    if partition == "shadow":
        require(set(stores) == {x["store_id"] for x in exposure or []}, "Missing shadow store exposure")
    # A shift ledger may also record the same outside-window delivery.
    # Count the same delivery ID once. A reminder must carry a new ID.
    known = vector(outside, "decision_id")
    extra = vector([] if outside_alerts is None else outside_alerts, "decision_id")
    outside.extend(dict(a,trial_id=None,useful=False) for k,a in extra.items() if k not in known)
    alerts = [a for r in rows for a in r["alerts"]] + outside
    vector(alerts, "decision_id")
    n, useful = len(alerts), sum(a["useful"] for a in alerts)
    workload.update(surfaced=n, useful=useful, irrelevant=n-useful, precision=ratio(useful, n),
                    false_share=ratio(n-useful, n), outside=len(outside),
                    per_store_day=ratio(n-useful, workload["staffed_days"]),
                    per_camera_hour=ratio(n-useful, workload["camera_hours"]))
    deficits.update(shadow_camera_hours=max(0,100-workload["camera_hours"]),
                    shadow_staffed_days=max(0,10-workload["staffed_days"]))
    shadow_gates = dict(camera_hours=not deficits["shadow_camera_hours"], staffed_days=not deficits["shadow_staffed_days"],
                        precision=n > 0 and 5*useful >= 4*n,
                        burden=workload["staffed_days"] > 0 and n-useful < 2*workload["staffed_days"],
                        coverage=workload["usable_fraction"] is not None and workload["usable_fraction"] >= .995)
    # A numeric screen is never approval. Store permission, isolation, reliability and
    # natural sampling must be verified by the external release process.
    return dict(schema_version=1, mode=mode, protocol=protocol, partition=partition,
                **stats, cluster=cluster, groups=groups, gates=gates, deficits=deficits,
                workload=workload, shadow_gates=shadow_gates, alerts=alerts,
                trials=[{k:v for k,v in r.items() if k not in ("items","alerts")} for r in rows],
                items=[i for r in rows for i in r["items"]],
                offline_numeric_pass=partition=="test" and all(gates.values()),
                shadow_numeric_pass=partition=="shadow" and all(shadow_gates.values()),
                release_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.bundle.read_text(encoding="utf-8-sig"))
    result = evaluate(**payload)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(encoded+"\n")


if __name__ == "__main__":
    main()
