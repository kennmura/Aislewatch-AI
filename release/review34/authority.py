"""No authority is issued in the app. Require additional signed, current reviewer records."""
from pathlib import Path
import os,re,sys,json
from .labels import exact,checksum,token,digest,parse,validate
from release.intake import gate
from release.hold29 import guard
from release.intake.gate import require,read_small,Blocked

KIT=Path(__file__).resolve().parents[2]
APP=KIT/'developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow'
RUNS=KIT/'release/runs'
DOMAIN=b'Aislewatch reviewed local experiments 34 v1\x00'
EXCLUSION='bb9303e034d4faf86bc649c143ac2250c4560471ddfc8fe3f2fb89e3f991b37f'
def setup():
    if str(APP) not in sys.path:sys.path.insert(0,str(APP))
def identifier(data):
    return digest(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def banned():
    raw=read_small(RUNS/'arms34/retired.json',32768)
    require(digest(raw)==EXCLUSION,'check_exclusions')
    digests=set(parse(raw)['rows'].values())
    require(len(digests)==50 and all(map(checksum,digests)),'index_length')
    digests.update(('2f36b0c9e8dbad8abe634f85d39b6dd4e0009c95c0457571a76e9af723bb726d',
                    '236c4d4a7d89f40a46ad31882559025e2d40d94efa387ab75ff4e2dc4c72bc38'))
    return digests
def verify_signature(root,raw):
    key=os.environ.get('AISLEWATCH_REVIEW_PUBLIC_KEY','')
    require(checksum(key) and key!=os.environ.get('AISLEWATCH_INTAKE_PUBLIC_KEY',''),'separate_reviewer_key')
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    try: Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(read_small(root/'review.sig',64),DOMAIN+raw)
    except (InvalidSignature,ValueError):raise Blocked('review_signature') from None
def check_grant(g,worksheet,rows,fit):
    exact(g,'schema day worksheet_sha256 approved_fit comparison_sha256 independent_archive_clear reviews')
    require(g['schema']=='review34.v1' and g['day']==gate.today().isoformat() and
            g['worksheet_sha256']==digest(worksheet) and g['independent_archive_clear'] is True,'unapproved_or_stale')
    require(type(g['approved_fit']) is bool and (not fit or g['approved_fit'] is True),'no_fit_authority')
    require(checksum(g['comparison_sha256']) if g['approved_fit'] else g['comparison_sha256'] is None,'diagnosis_required')
    selected={r['video_id']:r for r in rows if r['split']=='val' or (r['split']=='train' and g['approved_fit'])}
    require(selected and type(g['reviews']) is dict and set(g['reviews'])==set(selected),'cohort_incomplete')
    for key,entry in g['reviews'].items():
        exact(entry,'label_sha256 first second adjudicator agreement_sha256 all_products reviewed_native training')
        actors=[entry[k] for k in ('first','second','adjudicator')]
        require(all(map(token,actors)) and len(set(actors))==3 and checksum(entry['agreement_sha256'])
                and checksum(entry['label_sha256']) and entry['all_products'] is True
                and entry['reviewed_native'] is True and entry['training'] is (selected[key]['split']=='train'),'incomplete_human_review')

def open_snapshot(folder,fit,full=True):
    root=Path(folder)
    require(re.fullmatch('aw-intake-[0-9a-f]{16}',root.name),'dedicated_root_required')
    raw=read_small(root/'worksheet.csv',1024**2)
    rows=guard.validate(raw)
    deny=banned()
    require(all(not deny.intersection((r['source_sha256'],r['sha256'])) for r in rows),'excluded_public_or_seen')
    gate.verify(raw,root)
    graw=read_small(root/'review.json',262144)
    verify_signature(root,graw)
    g=parse(graw)
    check_grant(g,raw,rows,fit)
    if full:
        result=guard.screen(root,signed=True)
        require(result['status']=='AWAITING_HUMAN_REVIEW' and result['hold29']==guard.RULE
              and result['supplement']=='hold28-gr1-v1' and result['fit_authorized'] is False,'intake_required')
    records=[];total=0
    for r in rows:
        role=r['split']
        if role!='val' and not (fit and role=='train'):continue
        k=r['video_id']
        entry=g['reviews'][k]
        data=read_small(root/'labels'/(k+'.json'),16*1024**2)
        total+=len(data)
        require(total<=32*1024**2 and digest(data)==entry['label_sha256'],'correction_or_review_changed')
        doc=validate(parse(data),r['sha256'],role)
        path=root/'assets'/(k+'.mp4')
        gate.verify_asset(path,r['sha256'])
        records.append((r,entry,doc,path))
    require(read_small(root/'worksheet.csv',1024**2)==raw and read_small(root/'review.json',262144)==graw,'snapshot_changed')
    return g,records,identifier([digest(raw),digest(graw)])
