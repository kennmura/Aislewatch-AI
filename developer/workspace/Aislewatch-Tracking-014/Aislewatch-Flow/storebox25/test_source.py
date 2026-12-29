"""All generated profile data. Do not supply camera details."""
from copy import deepcopy
from unittest import TestCase
from xml.etree.ElementTree import Element,SubElement
from .sample import original,profile,sample
from .source import group,source_of


class Profiles(TestCase):
    def test_groups(self):
        root=sample()
        base=original(root)
        self.assertEqual(base[0]["label"],base[2]["label"])
        self.assertNotEqual(base[0]["label"],base[1]["label"])
        out=group(root,base)
        self.assertEqual([x["source_group"] for x in out],[1,1,2,None])
        self.assertEqual([x["alternatives"] for x in out],[2,2,1,None])
        self.assertEqual([x["token"] for x in out],[x["token"] for x in base])
        self.assertNotIn("private-source",str(out))
        self.assertIn("30 fps",out[0]["encoder"])
        self.assertIn("10 fps",out[1]["encoder"])

    def test_namespace(self):
        root=sample()
        for item in root.iter():
            item.tag="{urn:example}"+item.tag
        self.assertEqual(group(root,original(root))[0]["alternatives"],2)

    def test_missing_information(self):
        for value in ("",None," ","x y","test@example","x"*129,"\n","X\x00"):
            root=sample()
            node=root[0].find("./VideoSourceConfiguration/SourceToken")
            node.text=value
            out=group(root,original(root))
            self.assertIsNone(out[0]["source_group"])
            self.assertIsNone(out[0]["alternatives"])
            self.assertEqual(out[1]["alternatives"],1)
            self.assertIsNone(out[3]["alternatives"])

    def test_multiple_sources(self):
        for change in ("config","key","sub","attribute","missing"):
            node=sample()[0]
            conf=node.find("VideoSourceConfiguration")
            key=conf.find("SourceToken")
            if change=="config": node.append(deepcopy(conf))
            if change=="key": conf.append(deepcopy(key))
            if change=="sub": SubElement(key,"Other")
            if change=="attribute": key.set("another","value")
            if change=="missing": conf.remove(key)
            self.assertIsNone(source_of(node))

    def test_bad_profile_order(self):
        root=sample()
        base=original(root)
        for invalid in (base[:3],base[::-1],base+base,[]):
            with self.assertRaises(ValueError):
                group(root,invalid)
        for value in ("p1",""):
            root[1].set("token",value)
            with self.assertRaises(ValueError):
                group(root,base)

    def test_encoder(self):
        root=sample()
        first=root[0].find("VideoEncoderConfiguration")
        root[0].append(deepcopy(first))
        with self.assertRaises(ValueError):
            group(root,original(root))
        root=sample()
        root[0].remove(root[0].find("VideoEncoderConfiguration"))
        self.assertEqual(len(group(root,original(root))),3)
        root[1].find(".//Width").text="99999999"
        self.assertIn("resolution unknown",group(root,original(root))[0]["encoder"])

    def test_limit(self):
        root=Element("GetProfilesResponse")
        with self.assertRaises(ValueError):
            group(root,[])
        for i in range(64):
            profile(root,f"p{i}","1",640)
        self.assertEqual(group(root,original(root))[-1]["alternatives"],64)
        profile(root,"extra","2",640)
        with self.assertRaises(ValueError):
            group(root,original(root))

    def test_do_not_relay_names_or_codec(self):
        root=sample()
        root[0].find("Name").text="private-source-a"
        root[0].find(".//Encoding").text="not-a-codec"
        out=group(root,original(root))
        self.assertNotIn("private-source",str(out))
        self.assertNotIn("not-a-codec",str(out))
        self.assertEqual(len({row["label"] for row in out}),4)
