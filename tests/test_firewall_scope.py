"""
The phone servers' firewall rule only accepts the local subnet, and an older rule from this app that is
open to any remote address is reported so the user can re-apply it (sensor/phone_camera.py).
"""
from __future__ import annotations

import unittest
from unittest import mock

from sensor.phone_camera import _FIREWALL_RULE_NAME, PhoneCameraServer

OLD_RULE = f"v2.33|Action=Allow|Active=TRUE|Dir=In|Protocol=6|LPort=8443|Name={_FIREWALL_RULE_NAME}|"
NEW_RULE = (f"v2.33|Action=Allow|Active=TRUE|Dir=In|Protocol=6|LPort=8443|RA4=LocalSubnet|RA6=LocalSubnet|"
            f"Name={_FIREWALL_RULE_NAME}|")
OTHER_APP_RULE = "v2.33|Action=Allow|Active=TRUE|Dir=In|Protocol=6|LPort=8443|Name=Some Other App|"


class TestFirewallScope(unittest.TestCase):
    def test_old_open_rule_is_flagged_and_new_rule_is_lan_only(self):
        parse = PhoneCameraServer._parse_firewall_rule
        self.assertTrue(PhoneCameraServer._is_unscoped_own_rule(parse(OLD_RULE), _FIREWALL_RULE_NAME))
        self.assertFalse(PhoneCameraServer._is_unscoped_own_rule(parse(NEW_RULE), _FIREWALL_RULE_NAME))
        # A rule the user made for another program is never touched or flagged
        self.assertFalse(PhoneCameraServer._is_unscoped_own_rule(parse(OTHER_APP_RULE), _FIREWALL_RULE_NAME))

    def test_check_reports_old_rule_as_needing_rescope(self):
        import sys
        if sys.platform != "win32":
            self.skipTest("Windows registry")

        def fake_rules(rules):
            key = mock.MagicMock()
            key.__enter__.return_value = key
            return (mock.patch("winreg.OpenKey", return_value=key),
                    mock.patch("winreg.QueryInfoKey", return_value=(0, len(rules), 0)),
                    mock.patch("winreg.EnumValue", side_effect=[("id", r, 1) for r in rules]))

        for rules, allowed, flagged in ((([OLD_RULE]), False, True), (([NEW_RULE]), True, False),
                                        (([OLD_RULE, OTHER_APP_RULE]), True, True)):
            patches = fake_rules(rules)
            with patches[0], patches[1], patches[2]:
                res = PhoneCameraServer.check_windows_firewall_rule(8443)
            self.assertEqual(res["port_rule_allowed"], allowed, rules)
            self.assertEqual(bool(res.get("needs_lan_scope")), flagged, rules)

    def test_new_rule_command_is_scoped_to_local_subnet(self):
        import sys
        if sys.platform != "win32":
            self.skipTest("Windows only")
        with mock.patch("ctypes.windll.shell32.IsUserAnAdmin", return_value=1), \
             mock.patch("subprocess.run") as run:
            run.return_value.returncode = 0
            ok, msg = PhoneCameraServer.ensure_windows_firewall_rule(8443)
        cmd = run.call_args[0][0][-1]
        self.assertTrue(ok)
        self.assertIn("remoteip=localsubnet", cmd)
        self.assertIn("local network", msg)


if __name__ == "__main__":
    unittest.main()
