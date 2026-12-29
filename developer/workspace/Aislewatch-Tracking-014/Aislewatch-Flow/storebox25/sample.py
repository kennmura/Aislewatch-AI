"""Generated XML response objects. Methods performing transport are disabled."""
from contextlib import contextmanager
from xml.etree.ElementTree import Element,SubElement
from unittest.mock import patch
from storebox17 import onvif


def profile(root,key,source,width,*,name="Live"):
    p=SubElement(root,"Profiles",token=key)
    SubElement(p,"Name").text=name
    if source is not None:
        node=SubElement(p,"VideoSourceConfiguration",token="config-"+key)
        SubElement(node,"SourceToken").text=source
    encoder=SubElement(p,"VideoEncoderConfiguration")
    SubElement(encoder,"Encoding").text="H264"
    res=SubElement(encoder,"Resolution")
    SubElement(res,"Width").text=str(width)
    SubElement(res,"Height").text=str(round(width*9/16))
    rate=SubElement(encoder,"RateControl")
    SubElement(rate,"FrameRateLimit").text="10" if width<1280 else "30"
    return p


def sample():
    root=Element("GetProfilesResponse")
    profile(root,"p1","private-source-a",1920)
    profile(root,"p2","private-source-a",640)
    profile(root,"p3","private-source-b",1920)
    profile(root,"p4",None,640)
    return root


@contextmanager
def offline(root):
    with patch.object(onvif,"media_endpoint",return_value=None),patch.object(onvif,"ask",return_value=root), \
         patch.object(onvif,"post",side_effect=AssertionError("Transport disabled")) as send:
        yield
        send.assert_not_called()


def original(root):
    with offline(root):
        return onvif.profiles({})


if __name__=="__main__":
    result=original(sample())
    print(len(result),"choices. Grouped",sum("source_group" in p for p in result))
    print("Different supplied sources have identical labels",result[0]["label"]==result[2]["label"])
    print("Same supplied source has different labels",result[0]["label"]!=result[1]["label"])
