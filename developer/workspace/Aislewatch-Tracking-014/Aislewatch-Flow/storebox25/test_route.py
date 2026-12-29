from unittest import TestCase
from . import route


class Routes(TestCase):
    def test_original_budget_and_role(self):
        for name,code,steps in (("denied",403,["role"]),("capacity",409,["role","budget"]),
                                 ("busy",409,["role","budget"]),("duplicate",422,["role","budget","profiles"])):
            result,info,stage=route.request(name)
            self.assertEqual((result,stage),(code,steps))
            self.assertNotIn("profiles",info)
            self.assertNotIn("private-source",str(info))

    def test_real_mount_fake_input(self):
        code,data,stage=route.request("available")
        self.assertEqual(code,200)
        self.assertEqual(stage,["role","budget","profiles"])
        self.assertEqual([row["source_group"] for row in data["profiles"]],[1,1,2,None])
        self.assertNotIn("private-source",str(data))
        self.assertTrue(all(set(row)=={"source_group","alternatives","label","encoder","token"}
                            for row in data["profiles"]))
