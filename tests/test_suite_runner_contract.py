"""Contract of the integrated runner (test_suite.py) and of the server port defaults.

These pins guard the refactors of the runner: the default run keeps the same 20 entries in the same
order, prints the same '19/19' banner and keeps the user's real ports out of the run.
"""

import ast
import inspect
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_SUITE_PATH = BASE_DIR / "test_suite.py"

EXPECTED_SUITE_NAMES = [
    "ModularProjectStructure",
    "ConfigManager",
    "KinectSharedMemory",
    "HandAnchorFilter",
    "AdaptiveSmoother",
    "SkeletonCalibrator",
    "PoseTracker",
    "TrackingOverlay",
    "CameraManager",
    "TelemetryBenchmark",
    "PS4NativeBackend",
    "StereoVisionEngine",
    "DS4Controller",
    "KinectEmulator",
    "SessionLogger",
    "PersonLockSubsystem",
    "ArmRaiseGesture",
    "PhoneCameraWebApp",
    "MultiPlayerTracking",
    "ModularUnitTests",
]

SUCCESS_BANNER = "ALL TESTS PASSED SUCCESSFULLY (19/19)"


def _source() -> str:
    return TEST_SUITE_PATH.read_text(encoding="utf-8")


def _is_suite_entry(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Tuple)
        and len(node.elts) == 2
        and isinstance(node.elts[0], ast.Constant)
        and isinstance(node.elts[0].value, str)
        and isinstance(node.elts[1], (ast.Name, ast.Call))
    )


def _suite_list_literals(tree: ast.AST) -> list:
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.List) and node.elts and all(_is_suite_entry(e) for e in node.elts)
    ]


class TestSuiteRunnerContract(unittest.TestCase):
    def test_default_suite_order_is_pinned(self):
        literals = _suite_list_literals(ast.parse(_source()))
        self.assertEqual(len(literals), 1, "expected exactly one (name, fn) suite list in test_suite.py")
        names = [entry.elts[0].value for entry in literals[0].elts]
        self.assertEqual(names, EXPECTED_SUITE_NAMES)

    def test_success_banner_literal(self):
        self.assertEqual(_source().count(SUCCESS_BANNER), 1)

    def test_isolated_env_seeds_ephemeral_ports(self):
        tree = ast.parse(_source())
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_isolated_test_environment"]
        self.assertEqual(len(funcs), 1)
        seeded = {}
        for node in ast.walk(funcs[0]):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "seed_cfg"
                and isinstance(target.slice, ast.Constant)
                and isinstance(node.value, ast.Constant)
            ):
                seeded[target.slice.value] = node.value.value
        self.assertEqual(seeded.get("phone_cam_port"), 0)
        self.assertEqual(seeded.get("phone_ctrl_port"), 0)

    def test_server_factory_default_ports(self):
        from sensor.phone_camera import PhoneCameraServer, get_phone_camera_server
        from sensor.phone_controller import PhoneControllerServer, get_phone_controller_server
        from webapp.server import PhoneWebAppServer, get_phone_webapp_server

        def port_default(fn):
            return inspect.signature(fn).parameters["port"].default

        self.assertEqual(port_default(get_phone_camera_server), 8443)
        self.assertEqual(port_default(PhoneCameraServer.__init__), 8443)
        self.assertEqual(port_default(get_phone_controller_server), 8444)
        self.assertEqual(port_default(PhoneControllerServer.__init__), 8444)
        self.assertEqual(port_default(get_phone_webapp_server), 8445)
        self.assertEqual(port_default(PhoneWebAppServer.__init__), 8445)


if __name__ == "__main__":
    unittest.main()
