"""Review the historical generated-clip consistency test and its end-of-file handling."""
import json
from pathlib import Path
from . import formats,finalize
from .formats import HERE,PROFILES,CASES,checksum,vision


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def load(p):
    return json.loads(p.read_bytes())


def verify():
    raw=HERE/"raw"
    before=load(raw/"freeze.json")
    check(before==dict(code=checksum(Path(formats.__file__)),protocol=checksum(HERE/"PLAN.md"),
           ffmpeg=checksum(Path(vision.ffmpeg())),detector=checksum(Path(vision.__file__)),
           generated_only=True,field=False,release=False),"Decoder identity changed")
    after=load(HERE/"finalized.json")
    check(after["code"]==checksum(Path(finalize.__file__)) and after["plan"]==checksum(HERE/"EOF-PLAN.md")
          and after["generated"] is True and after["release"] is False,"Updated timing logic")
    cases={(profile,duration,peak,"normal") for profile in PROFILES for duration,peak in CASES}
    cases.update(("avc",10,8,fault) for fault in ("error","cancel","replace_failure","deleted","rollover"))
    check(len(cases)==len(after["rows"])==21,"Incorrect replay size")
    for r in after["rows"]:
        k=(r["profile"],r["duration"],r["peak"],r["mode"])
        check(k in cases,"Unexpected replay")
        cases.remove(k)
        tag,d,p,mode=k
        old=load(raw/(tag+"-"+str(d)+"-"+str(p)+".json"))
        check((old["profile"],old["duration"],old["peak"])==(tag,d,p),"Unmatched example")
        check(formats.issues(old)==old["issues"]==(["stream unfinished extension"] if p==8 else []),
              "Unexpected original behavior")
        check(r["received"]==(47 if mode in ("cancel","error") else d*5),"Missing input")
        check(len(r["events"])==int(p is not None and mode!="deleted"),"Card count")
        for e in r["events"]:
            check(e["poster"]==old["stream"]["events"][0]["poster"] and e["peak"]==p,"Poster or peak changed")
            check(e["late_update"] is False and e["start"]<=p<e["stop"]<=d,"Invalid final event")
            check(e["frames"]==round((e["stop"]-e["start"])*5),"Invalid duration")
            if p==3:
                check(e["state"]=="saved" and e["stop"]==8.,"Incomplete regular extension")
            else:
                check(e["state"]=="short" and e["first_end"]==9.2 and
                      e["stop"]==(10. if mode=="normal" else 9.2),"Mislabeled incomplete evidence")
    check(not cases,"Missing cases")
    print("16 file comparisons and 21 generated finalization cases verified. No field evidence.")


if __name__=="__main__":
    verify()
