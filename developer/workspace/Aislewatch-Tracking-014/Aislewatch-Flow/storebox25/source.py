"""Source groups valid only within one device response. No connections or storage."""
from collections import Counter
import re
from storebox18.overlay import report_setting


def source_of(node):
    sources=node.findall("./{*}VideoSourceConfiguration")
    if len(sources)!=1:
        return None
    keys=sources[0].findall("./{*}SourceToken")
    if len(keys)!=1 or len(keys[0]) or keys[0].attrib:
        return None
    token=keys[0].text
    return token if type(token) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",token) else None


def group(root,choices):
    nodes=root.findall("./{*}Profiles")
    if not 1<=len(nodes)<=64:
        raise ValueError("Unsupported profile count")
    indexes={}
    used=set()
    for node in nodes:
        key=node.get("token")
        if not key or key in used:
            raise ValueError("Ambiguous profile list")
        used.add(key)
        encoders=node.findall("./{*}VideoEncoderConfiguration")
        if len(encoders)>1:
            raise ValueError("Ambiguous encoder")
        if encoders:
            indexes[key]=(source_of(node),report_setting(encoders[0]))
    if not choices or list(indexes)!=[x["token"] for x in choices]:
        raise ValueError("Changed profile order")
    counts=Counter(s for s,_ in indexes.values() if s is not None)
    order={src:i+1 for i,src in enumerate(counts)}
    result=[]
    for i,item in enumerate(choices,1):
        src,encoder=indexes[item["token"]]
        # The response contains no new raw hardware identifiers. Existing
        # profile keys stay local and are still needed to select that profile.
        result.append(dict(token=item["token"],label=f"Profile {i}",encoder=encoder,
                      source_group=order.get(src),alternatives=counts.get(src)))
    return result
