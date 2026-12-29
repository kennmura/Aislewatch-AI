"""Deterministic observation challenges only. No recognition or footage scores."""
from dataclasses import dataclass,replace
from pathlib import Path
import argparse
import hashlib
import json
import runpy
from edge import pilot_state as state
from edge.pilot_features import MODEL

ROOT=Path(__file__).resolve().parents[1]
CONTRACT="49443361759c3922c4b78455b8a2b0bc0b82a279c9cff22001667c6612878ce5"
DEST={"shelf","basket","cart"}
SHELVES={"A","B"}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check_plan(plan):
    groups=plan["fixtures"]
    seen=set()
    for name in ("train","val","calibration"):
        ids=groups[name]
        if not ids or any(type(i) is not int for i in ids) or len(set(ids))!=len(ids) or seen.intersection(ids):
            raise ValueError("Empty, repeated or crossed fixture group")
        seen.update(ids)
    if plan.get("test") or plan.get("shadow"):
        raise ValueError("Policy CI cannot use protected splits")
    return {name:len(ids) for name,ids in groups.items()}


def contract():
    path=next((p/"checks"/"placement_contract.py" for p in (ROOT,*list(ROOT.parents)[:3])
               if (p/"checks"/"placement_contract.py").is_file()),None)
    if path is None or digest(path)!=CONTRACT:
        raise ValueError("Original placement contract missing or changed")
    ref=runpy.run_path(str(path))
    base=ref["Evidence"]("a","a",True,True,True,True)
    basket=replace(base,class_id=5,schema=ref["SCHEMA"],approved_receptacle=True,inside_interior=True)
    cases=[("id_"+str(i),replace(basket,class_id=i)) for i in range(13)]
    for k in ("separated","continuous_or_verified_link","release_visible","stable_after_release",
              "approved_receptacle","inside_interior"):
        cases.append((k,replace(basket,**{k:False})))
    for k,params in (("float",dict(class_id=5.0)),("wrong_schema",dict(schema="COCO")),
                     ("conflict",dict(conflicting=True)),("unmapped",dict(class_id=17)),
                     ("other_item",dict(observed_item="b")),("put_only",dict(pickup_id="")),
                     ("overlap",dict(shelf_id="B")),("unknown",dict(conflicting=None))):
        cases.append((k,replace(basket,**params)))
    for k in ("A","B","outside"):
        cases.append(("shelf_"+k,replace(base,shelf_id=k)))
    return [dict(case=k,expected=ref["propose"](e,SHELVES),actual=state.destination(e,SHELVES)) for k,e in cases]


@dataclass(frozen=True)
class Case:
    name:str
    data:list
    pickup:bool=True
    release:str|None=None
    review:int=0
    reopen:int=0


def trajectory(rate=12,*,move=True,stock=True):
    out=[]
    for i in range(10):
        dist=min(3,max(0,i-1)*.48) if move else 0.
        out.append(state.Observation(i/rate,[.10+.09*dist,.30,.08,.1],dist,.6 if dist else .0,
                 i>=1,zone="A" if dist<.65 else None,prior_stock=stock and i==0,confidence=.88))
    return out


def extend(data,n,rate=12,**kw):
    args=dict(hand=False,zone=None,speed=.025,stable=True,prior_stock=False,
              inside=False,container=None,equipment_ok=False,conflict=False,gap=False,visible=True,boundary=False)
    args.update(kw)
    return data+[replace(data[-1],time=data[-1].time+(i+1)/rate,**args) for i in range(n)]


def receptacle(name="basket",**kw):
    return dict(dict(container=name,inside=True,equipment_ok=True),**kw)


def cases():
    path=trajectory()
    yield Case("clerk_touch_only",trajectory(move=False),False)
    yield Case("carried_into_view",trajectory(stock=False),False)
    yield Case("walkby", [replace(o,hand=False) for o in path],False)
    yield Case("shelf_motion_without_hand",[replace(o,hand=False) for o in trajectory(move=False)],False)
    yield Case("touch_under_threshold",[replace(o,offset=min(o.offset,.649)) for o in path],False)
    yield Case("two_samples_only",path[:5],False)
    yield Case("short_clip_held",path)
    yield Case("boundary_once",extend(path,8,hand=True,boundary=True,stable=False),review=1)
    yield Case("boundary_unattended",extend(path,8,boundary=True))
    yield Case("unmonitored_display",extend(path,14,zone="outside"))
    yield Case("passing_basket",extend(path,3,**receptacle()))
    yield Case("empty_cart_pass",extend(trajectory(move=False),14,**receptacle("cart")),False)
    yield Case("inside_without_release",extend(path,14,hand=True,**receptacle()))
    yield Case("not_interior",extend(path,14,**receptacle(inside=False)))
    yield Case("unapproved",extend(path,14,**receptacle(equipment_ok=False)))
    yield Case("personal_bag",extend(path,14,**receptacle("bag")))
    yield Case("bag_on_cart",extend(path,14,**receptacle("attached_bag")))
    yield Case("shelf_container_overlap",extend(path,14,zone="A",**receptacle()))
    yield Case("unstable_shelf",extend(path,15,zone="B",stable=False,speed=.5))
    yield Case("early_stop",extend(path,5,zone="A"))
    yield Case("approach_only",extend(path,10,zone="B",hand=True))
    for key,change in (("crossing_lookalike",dict(conflict=True)),("release_hidden",dict(visible=False)),
                       ("detection_gap_at_release",dict(gap=True))):
        observations=extend(path,14,zone="B")
        observations[len(path)]=replace(observations[len(path)],**change)
        yield Case(key,observations)
    cut=extend(path,14,zone="B")
    yield Case("clock_gap",path+[replace(x,time=x.time+1) for x in cut[len(path):]])
    yield Case("fresh_slot_each_frame",path+[replace(x,zone="B" if i%2 else "A")
               for i,x in enumerate(extend(path,14)[len(path):])])
    for hz in (5,10,12,15):
        for zone in ("A","B"):
            yield Case(f"shelf_{zone}_{hz}",extend(trajectory(hz),2*hz,hz,zone=zone),release=zone)
        for name in ("basket","cart"):
            yield Case(f"{name}_{hz}",extend(trajectory(hz),2*hz,hz,**receptacle(name)),release=name)
    basket=extend(path,15,**receptacle())
    left=extend(basket,4,hand=True,speed=.42,stable=False)
    yield Case("basket_withdrawal",left,release="basket",reopen=1)
    yield Case("moving_cart_stable_relative",extend(path,16,speed=.31,**receptacle("cart")),release="cart")
    # Distinct item streams are interleaved in exercise(). Their x coordinates
    # cross, while the supplied association remains explicit and unambiguous.
    yield Case("crossing_A",extend(path,15,zone="B"),release="B")
    yield Case("crossing_B",[replace(o,box=[.72-o.box[0],*o.box[1:]])
                             for o in extend(path,15,**receptacle())],release="basket")


def exercise(learned):
    fixtures=list(cases())
    episodes={c.name:state.Episode(c.name,"A",SHELVES,learned=learned) for c in fixtures}
    events={c.name:[] for c in fixtures}
    for _,name,o in sorted((o.time,c.name,o) for c in fixtures for o in c.data):
        events[name].extend(episodes[name].update(o))
    rows=[]
    for c in fixtures:
        stream=episodes[c.name]
        e=events[c.name]
        e.extend(stream.end(c.data[-1]))
        if any(x["item_id"]!=c.name or x["verified"] is not False for x in e):
            raise ValueError("Invalid product identity or automatic verification")
        kinds=[x["kind"] for x in e]
        placements=[x["destination"] for x in e if x["kind"] in DEST]
        expected=[c.release] if c.release else []
        valid=placements==expected and kinds.count("pickup")==int(c.pickup) and (
            kinds.count("review")==c.review and kinds.count("reopen")==c.reopen)
        rows.append(dict(name=c.name,expected_placement=expected,placements=placements,
                         expected_pickup=c.pickup,expected_reviews=c.review,expected_reopens=c.reopen,
                         kinds=kinds,times=[x["seconds"] for x in e],phase=stream.phase,passed=valid))
    controls=[r for r in rows if not r["expected_placement"]]
    releases=[r for r in rows if r["expected_placement"]]
    return dict(rows=rows,total=len(rows),passed=sum(r["passed"] for r in rows),
                failed=[r["name"] for r in rows if not r["passed"]],
                controls=len(controls),false_closures=sum(bool(r["placements"]) for r in controls),
                releases=len(releases),accepted=sum(r["placements"]==r["expected_placement"] for r in releases),
                wrong_target=sum(bool(r["placements"]) and r["placements"]!=r["expected_placement"] for r in releases),
                no_pickup=sum(not r["expected_pickup"] for r in rows),
                spurious_pickups=sum(not r["expected_pickup"] and "pickup" in r["kinds"] for r in rows))


def audit():
    plan=Path(__file__).with_name("pilot_plan.json")
    groups=check_plan(json.loads(plan.read_text(encoding="utf8")))
    reference=contract()
    comparisons={"simple":exercise(False),"temporal":exercise(True)}
    passed=all(r["expected"]==r["actual"] for r in reference) and all(
                  not report["failed"] for report in comparisons.values())
    return dict(scope="Observation-level policy CI only. No pixels or recognition metrics.",
                release_eligible=False,policy_checks_pass=passed,fixtures=groups,model_sha256=digest(MODEL),
                plan_sha256=digest(plan),state_sha256=digest(Path(state.__file__)),contract_sha256=CONTRACT,
                contract=reference,**comparisons)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    out=p.parse_args().out
    report=audit()
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for variant in ("simple","temporal"):
        print(variant,{k:v for k,v in report[variant].items() if k!="rows"})
    return 0 if report["policy_checks_pass"] else 2


if __name__=="__main__":
    raise SystemExit(main())
