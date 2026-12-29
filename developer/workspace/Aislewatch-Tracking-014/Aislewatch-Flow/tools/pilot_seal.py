"""Independent, local custodian for one paired evaluation. See docs/PILOT-SEAL.md."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import hashlib
import json
import re
import sqlite3
import sys
from . import pilot_data as data, pilot_score as scorer
from .pilot_data import digest, local, require


APP = Path(__file__).resolve().parents[1]
BASELINE = "cc00be7eb6ab2123f9ac6816f11297aa35d3b18f08ccfbaf17cc94cffa36c825"
# A single protected, backed-up account owns this registry across job locations.
REGISTRY = Path.home()/".aislewatch-evaluator"/"consumed.sqlite3"
FILES = ("manifest","permissions","audit","prior","baseline","weights","zones","thresholds",
         "hardware","settings","inference_adapter","validation","approvals","budget")
APPROVALS = ("independent_split_review","two_reviewers","no_known_overlap","continuous_replay",
             "untouched_labels","rights_review","exposure_verified","application_pass",
             "calibration_locked","isolated_operators","reviewed_adapter","target_hardware")
LABEL = re.compile("[0-9a-f]{64}")


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def key(x):
    return sha(encode(x))


def read(path):
    def pairs(entries):
        obj = dict(entries)
        require(len(entries)==len(obj), "Duplicate JSON keys")
        return obj
    result = json.loads(Path(path).read_text(encoding="utf-8-sig"),object_pairs_hook=pairs)
    require(isinstance(result,dict) and result,"Expected a nonempty JSON object")
    encode(result)
    return result


def code_hash():
    """Bind source code, assets, scorer and loader without user data or build products."""
    files = {}
    for name in ("edge","tools","web"):
        for p in sorted((APP/name).rglob("*")):
            if p.is_file() and p.suffix.lower() in (".py",".js",".mjs",".html",".css",".json",".npz",".onnx"):
                files[p.relative_to(APP).as_posix()] = digest(p)
    for name in ("run.py","requirements.txt"):
        files[name] = digest(APP/name)
    return key(files)


def _support(budget, part):
    if part=="shadow":
        require(budget["staffed_days"] >= 10 and budget["camera_hours"] >= 100,
                "Insufficient shadow exposure")
        return
    require(budget["stores"] >= 5 and budget["sessions"] >= 20, "Insufficient stores or sessions")
    for task in ("pickup","staff"):
        for cls,n in (("positives",200),("negatives",500)):
            totals=budget[task][cls]
            require(len(totals)==budget["stores"] and all(type(i) is int and i>=0 for i in totals)
                    and sum(totals)>=n and max(totals)*10<=3*sum(totals),"Insufficient class budget or concentration")
    for d in ("same_shelf","other_shelf","basket_cart"):
        require(type(budget[d]) is int and budget[d]>=100, "Missing visible releases")


def _development(validation):
    require(validation["partition"]=="val" and validation["schema_version"]==1,
            "A validation scorecard is required")
    for task in ("pickup","staff"):
        b=validation[task]
        require(scorer.binary(*(b[n] for n in ("tp","fn","fp","tn")))["point_pass"],
                "Development binary targets not met")
    for d in ("same_shelf","other_shelf","basket_cart"):
        a=validation["destinations"][d]
        x,n=a["correct"],a["total"]
        require(type(n) is int and type(x) is int and 0<n and n>=x and 5*x>=4*n,
                "Development placement targets not met")


def approval_binding(plan):
    """Hash reviewed identities and evidence hashes, excluding the review itself."""
    return key({k:plan["artifacts"][k]["sha256"] for k in FILES if k!="approvals"} |
               {k:plan[k] for k in ("partition","cohort","mode","protocol","version","label_sha256",
                                    "code_sha256","operator","reviewer","custodian")})


def inspect_plan(path):
    """Recheck all evidence without opening a label file or accessing the registry."""
    path=Path(path).resolve(strict=True)
    root=path.parent
    plan=read(path)
    require(plan["schema"]==1 and plan["partition"] in ("test","shadow"),"Unsealed split")
    part=plan["partition"]
    for k in ("mode","protocol","version","cohort","custodian","operator","reviewer"):
        scorer.ident(plan,k)
    require(len({plan[k].casefold() for k in ("custodian","operator","reviewer")})==3,
            "Review, inference and custody roles must differ")
    require(LABEL.fullmatch(plan["label_sha256"]) and plan["code_sha256"]==code_hash(),
            "Missing truth commitment or changed application")
    entries=plan["artifacts"]
    require(set(entries)==set(FILES),"Incomplete freeze")
    files={k:local(root,entries[k]["path"]) for k in FILES}
    hashes={k:digest(p) for k,p in files.items()}
    require(len(set(files.values()))==len(FILES) and all(
            p.stat().st_size and hashes[k]==entries[k]["sha256"] for k,p in files.items()),
            "Aliased, changed or empty evidence")
    require(hashes["baseline"]==BASELINE,"Unexpected 0.14 reference")
    review=read(files["approvals"])
    require(review["reviewer"]==plan["reviewer"] and all(review.get(k) is True for k in APPROVALS),
            "Missing independent approval")
    require(review["binding"]==approval_binding(plan), "Stale approvals")
    for k in ("hardware","settings","thresholds"):
        read(files[k])
    validation=read(files["validation"])
    require(validation["mode"]==plan["mode"], "Validation mode differs")
    _development(validation)
    _support(read(files["budget"]),part)
    rows=data.table(files["manifest"],data.FIELDS)
    history=data.inventory(files["prior"])
    data.authorize(rows,files["permissions"])
    media=(root/plan["media"]).resolve(strict=True)
    require(media.is_relative_to(root) and media.is_dir() and media!=root,"Private media root required")
    data.validate(rows,history,media)
    audit=read(files["audit"])
    require(audit["schema"]==1 and audit["status"]=="AWAITING_INDEPENDENT_REVIEW"
            and not audit["missing"] and not audit["quarantine"] and audit["prior_visual_missing"]==0 and
            audit["bindings"]==dict(manifest=hashes["manifest"],permissions=hashes["permissions"],
                                    prior=hashes["prior"],screen=digest(data.__file__)),
            "Incomplete, quarantined or changed split audit")
    by_id={r["video_id"]:r for r in rows}
    flat=[v for g in audit["groups"] for v in g]
    require(set(flat)==set(by_id) and len(flat)==len(by_id) and all(
        len({by_id[v]["split"] for v in g})==1 for g in audit["groups"]), "Inconsistent audit components")
    selected={k:r for k,r in by_id.items() if r["split"]==part}
    require(selected and set(data.DEV+data.SEALED)<={r["split"] for r in rows}, "Missing partitions")
    zones=read(files["zones"])
    require(set(zones)==set(selected) and all(isinstance(z,dict) and z.get("shelves")
            for z in zones.values()), "Calibration coverage differs")
    if part=="test":
        require(len({r["store_id"].casefold() for r in selected.values()})>=5
                and len({r["session_id"].casefold() for r in selected.values()})>=20,
                "Insufficient independent stores or sessions")
    # Consume media bytes as well as stable, case-insensitive lineage keys so a
    # renamed path, new cohort label, subset or superset cannot reset use.
    claims={key(["cohort",plan["cohort"].casefold()]),key(["labels",plan["label_sha256"]])}
    for row in selected.values():
        for k in ("sha256","video_id",*data.GROUP,"take_group","derivative_group","component_id"):
            if k in row:
                require(row[k] and row[k].casefold() not in data.BLANK,"Missing component key")
                claims.add(key([k,row[k].casefold()]))
        claims.add(key(["capture",row["video_id"].casefold()]))
        claims.add(key(["capture",row["parent_id"].casefold()]))
    for group in audit["groups"]:
        if group[0] in selected:
            claims.add(key(["component",sorted(by_id[v]["sha256"] for v in group)]))
    return plan, selected, claims


@contextmanager
def _transaction():
    REGISTRY.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
    db=sqlite3.connect(REGISTRY,isolation_level=None,timeout=10)
    try:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS claims (component TEXT PRIMARY KEY, job TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS jobs
                   (job TEXT PRIMARY KEY, state TEXT NOT NULL, paired BLOB, paired_sha TEXT, report BLOB)""")
        yield db
        db.commit()
    finally:
        db.close()


def _publish(path, obj):
    with Path(path).open("xb") as f:
        f.write(encode(obj)+b"\n")


def _frozen_model(plan):
    return key({k:plan["artifacts"][k]["sha256"] for k in
        ("weights","settings","hardware","thresholds","inference_adapter","baseline")} |
        dict(code_sha256=plan["code_sha256"],mode=plan["mode"]))


def reserve(path, request):
    require(not Path(request).exists(), "Request output exists")
    plan,selected,claims=inspect_plan(path)
    job=key(plan)
    with _transaction() as db:
        if plan["partition"]=="shadow":
            prior=db.execute("SELECT report FROM jobs WHERE job=? AND state='RETIRED'",
                             (plan["offline_job"],)).fetchone()
            require(prior and prior[0], "Verified offline job required")
            proof=json.loads(prior[0])
            require(proof["partition"]=="test" and proof["candidate"]["offline_numeric_pass"] and
                    proof["frozen_model"]==_frozen_model(plan),"Offline cohort failed or build changed")
        require(not any(db.execute("SELECT 1 FROM claims WHERE component=?",(c,)).fetchone()
                        for c in claims),"Holdout or component already consumed")
        db.executemany("INSERT INTO claims VALUES (?,?)",[(c,job) for c in sorted(claims)])
        db.execute("INSERT INTO jobs(job,state) VALUES (?, 'RESERVED')",(job,))
    # Only the selected sources, stripped of truth and other partitions, can leave custody.
    packet=dict(job=job,operator=plan["operator"],mode=plan["mode"],protocol=plan["protocol"],
                partition=plan["partition"],code_sha256=plan["code_sha256"],
                inputs={v:r["sha256"] for v,r in selected.items()},
                assets={k:plan["artifacts"][k]["sha256"] for k in
                        ("weights","settings","hardware","thresholds","inference_adapter","baseline","zones")})
    _publish(request,packet)
    return job


def _take(job, expected, next_state):
    # A crash after this point must leave the attempt burned.
    with _transaction() as db:
        row=db.execute("SELECT paired,paired_sha FROM jobs WHERE job=? AND state=?",(job,expected)).fetchone()
        require(row is not None, "Wrong phase, unknown job or already consumed")
        db.execute("UPDATE jobs SET state=? WHERE job=?",(next_state,job))
    return row


def commit(path,predictions):
    plan,selected,_=inspect_plan(path)
    job=key(plan)
    _take(job,"RESERVED","COMMIT_ATTEMPTED")
    packet=read(predictions)
    require(packet["job"]==job and packet["operator"]==plan["operator"], "Wrong job or operator")
    indexes=[]
    for role in ("candidate","baseline"):
        run=packet[role]
        require(run["source_hashes"]=={v:r["sha256"] for v,r in selected.items()}
                and run["complete_chronological_replay"] is True, "Missing streams or incomplete replay")
        by_id=scorer.vector(run["predictions"],"trial_id")
        require(by_id and all(r["status"]=="ok" and type(r["review"]) is bool for r in by_id.values()),
                "Decode failure or missing compatibility prediction")
        indexes.append(set(by_id))
    require(indexes[0]==indexes[1], "Unpaired encounters")
    raw=encode(packet)
    with _transaction() as db:
        changed=db.execute("""UPDATE jobs SET paired=?,paired_sha=?,state='COMMITTED'
                              WHERE job=? AND state='COMMIT_ATTEMPTED'""",(raw,sha(raw),job))
        require(changed.rowcount==1,"Job changed during commitment")
    return sha(raw)


def _compatibility(trials,rows):
    by_id=scorer.vector(rows,"trial_id")
    counts=dict(tp=0,fn=0,fp=0,tn=0)
    for t in trials:
        value=t["pickup_truth"]
        if value=="uncertain":
            continue
        prediction=by_id[t["trial_id"]]["review"]
        counts[("tp" if prediction else "fn") if value=="yes" else ("fp" if prediction else "tn")]+=1
    return scorer.binary(**counts)


def score(path,labels,output):
    require(not Path(output).exists(),"Report output exists")
    plan,selected,_=inspect_plan(path)
    job=key(plan)
    raw,checksum=_take(job,"COMMITTED","SCORING_ATTEMPTED")
    require(sha(raw)==checksum,"Stored predictions changed")
    paired=json.loads(raw)
    # First and only truth access. The ledger transition committed before this read.
    blob=Path(labels).read_bytes()
    require(sha(blob)==plan["label_sha256"],"Labels differ from pre-inference commitment")
    truth=json.loads(blob.decode("utf-8-sig"))
    trials=truth["trials"]
    seen=set()
    for t in trials:
        require(all(t[k]==plan[k] for k in ("mode","protocol","version")), "Trial metadata differs")
        views=t["video_ids"]
        require(views and len(set(views))==len(views) and all(v in selected and
                all(selected[v][k]==t[k] for k in ("store_id","session_id")) for v in views),
                "Unknown or incorrectly bound trial video")
        seen.update(views)
    require(seen==set(selected),"Trial ledger omits holdout videos")
    result=scorer.evaluate(trials,paired["candidate"]["predictions"],partition=plan["partition"],
                           exposure=truth.get("exposure"),outside_alerts=paired["candidate"].get("outside_alerts",[]))
    report=dict(job=job,partition=plan["partition"],paired_sha256=checksum,
                frozen_model=_frozen_model(plan),candidate=result,release_authorized=False,
                compatibility={k:_compatibility(trials,paired[k]["predictions"])
                               for k in ("candidate","baseline")},
                baseline_item_outcomes="UNMEASURED",baseline_staff_outcomes="UNMEASURED")
    with _transaction() as db:
        changed=db.execute("""UPDATE jobs SET report=?,state='RETIRED'
                              WHERE job=? AND state='SCORING_ATTEMPTED'""",(encode(report),job))
        require(changed.rowcount==1,"Job changed during scoring")
    _publish(output,report)
    return job


def recover(job,output):
    """Export a byte-identical completed report after interrupted file delivery."""
    with _transaction() as db:
        r=db.execute("SELECT report FROM jobs WHERE job=? AND state='RETIRED'",(job,)).fetchone()
        require(r and r[0],"No retired report")
        _publish(output,json.loads(r[0]))
    return job


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("code-hash")
    sub.add_parser("review-hash").add_argument("plan")
    sub.add_parser("inspect").add_argument("plan")
    for action,fields in (("reserve",["plan","request"]),("commit",["plan","predictions"]),
                          ("score",["plan","labels","output"]),("recover",["job","output"])):
        child=sub.add_parser(action)
        for field in fields:
            child.add_argument(field)
    args=vars(parser.parse_args())
    action=args.pop("action")
    print({"code-hash":code_hash,"review-hash":lambda p: approval_binding(read(p)),
           "inspect":lambda p: key(inspect_plan(p)[0]), "reserve":reserve,"commit":commit,
           "score":score,"recover":recover}[action](*args.values()))


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,sqlite3.Error) as error:
        print("WITHHELD",error,file=sys.stderr)
        raise SystemExit(2)
