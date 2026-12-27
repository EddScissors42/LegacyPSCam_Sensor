"""Contract of the integrated runner (test_suite.py) and of the server port defaults.

These pins guard the refactors of the runner: the default run keeps the same 20 entries in the same
order, prints the same '19/19' banner and keeps the user's real ports out of the run.
"""

import ast
import contextlib
import inspect
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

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


def _runner():
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    import test_suite

    return test_suite


class TestSuiteRunnerCli(unittest.TestCase):
    def test_parse_cli_defaults_run_everything(self):
        args = _runner()._parse_cli([])
        self.assertIsNone(args.only)
        self.assertIsNone(args.module)
        self.assertFalse(args.list)

    def test_parse_cli_ignores_unknown_arguments(self):
        args = _runner()._parse_cli(["--whatever", "x"])
        self.assertIsNone(args.only)

    def test_parse_cli_flattens_comma_separated_only(self):
        args = _runner()._parse_cli(["--only", "A,B", "--only", " C "])
        self.assertEqual(args.only, ["A", "B", "C"])

    def test_parse_cli_module_and_list(self):
        args = _runner()._parse_cli(["-m", "tests.test_x", "--module", "test_y", "--list"])
        self.assertEqual(args.module, ["tests.test_x", "test_y"])
        self.assertTrue(args.list)

    def test_build_suites_matches_pinned_order(self):
        names = [name for name, _fn in _runner()._build_suites()]
        self.assertEqual(names, EXPECTED_SUITE_NAMES)

    def test_select_suites_is_case_insensitive_and_keeps_canonical_order(self):
        runner = _runner()
        picked = runner._select_suites(runner._build_suites(), ["modularunittests", "CONFIGMANAGER"])
        self.assertEqual([name for name, _fn in picked], ["ConfigManager", "ModularUnitTests"])

    def test_select_suites_rejects_unknown_or_empty_selection(self):
        runner = _runner()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as unknown:
                runner._select_suites(runner._build_suites(), ["ConfigManager", "NoSuchSuite"])
            with self.assertRaises(SystemExit) as empty:
                runner._select_suites(runner._build_suites(), [])
        self.assertEqual(unknown.exception.code, 2)
        self.assertEqual(empty.exception.code, 2)

    def test_qualify_test_module_names(self):
        qualify = _runner()._qualify_test_module
        self.assertEqual(qualify("test_x"), "tests.test_x")
        self.assertEqual(qualify("tests.test_x.Case.test_y"), "tests.test_x.Case.test_y")
        self.assertEqual(qualify("tests/test_x.py"), "tests.test_x")
        self.assertEqual(qualify("tests\\test_x.py"), "tests.test_x")

    def test_module_with_an_only_that_leaves_it_out_still_runs_the_modules(self):
        runner = _runner()
        ran = []
        fake = [(name, (lambda name=name: ran.append(name))) for name in EXPECTED_SUITE_NAMES]
        with mock.patch.object(runner, "_build_suites", return_value=fake), \
                mock.patch.object(runner, "_isolated_test_environment", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            runner.run_all_tests(only=["ConfigManager"], modules=["test_x"])
        self.assertEqual(ran, ["ConfigManager", "ModularUnitTests"])

    def test_modular_entry_forwards_selected_modules(self):
        entries = dict(_runner()._build_suites(["test_x"]))
        partial = entries["ModularUnitTests"]
        self.assertEqual(partial.args, (["test_x"],))
        default = dict(_runner()._build_suites())["ModularUnitTests"]
        self.assertEqual(default.args, (None,))


class TestHardwareTestsOptIn(unittest.TestCase):
    def test_flag_is_exactly_one(self):
        runner = _runner()
        for value, expected in (("1", True), (" 1 ", True), ("0", False), ("", False), ("true", False)):
            with mock.patch.dict(os.environ, {runner.HW_TESTS_ENV: value}):
                self.assertIs(runner.hardware_tests_enabled(), expected, repr(value))
        with mock.patch.dict(os.environ):
            os.environ.pop(runner.HW_TESTS_ENV, None)
            self.assertFalse(runner.hardware_tests_enabled())

    def test_live_ps4_capture_runs_only_when_opted_in(self):
        from sensor.ps4_backend import PS4UsbDevice

        runner = _runner()
        attached = {"connected": True, "winusb_bound": True, "bootloader": False, "state": "READY"}
        for flag, expected_calls in (("", 0), ("1", 1)):
            with mock.patch.dict(os.environ, {runner.HW_TESTS_ENV: flag}), \
                    mock.patch.object(PS4UsbDevice, "probe_hardware_status", return_value=attached), \
                    mock.patch.object(runner, "_run_live_ps4_capture") as live, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                runner.test_ps4_native_backend()
            self.assertEqual(live.call_count, expected_calls, repr(flag))
            if not expected_calls:
                self.assertIn("Live PS4 Camera capture skipped", out.getvalue())


class _FakeRunningServer:
    def __init__(self, port):
        self.running = True
        self.actual_port = port
        self.stop_calls = 0

    def stop(self):
        self.stop_calls += 1
        self.running = False


class TestIsolatedEnvironmentHermeticity(unittest.TestCase):
    def test_no_camera_warmup_or_ps4_init_inside_and_restored_after(self):
        from sensor.camera_manager import CameraManager
        from ui.controllers.camera_controller import CameraController

        orig_init = CameraManager.__dict__["initialize_ps4_camera"]
        orig_fired = CameraController.__dict__["_warmup_timer_fired"]
        with _runner()._isolated_test_environment():
            ok, msg = CameraManager.initialize_ps4_camera()
            self.assertFalse(ok)
            self.assertIn("disabled", msg)
            self.assertIsNot(CameraController.__dict__["_warmup_timer_fired"], orig_fired)

            class _Probe:
                started = False

                def start_warmup_async(self):
                    self.started = True

            probe = _Probe()
            CameraController._warmup_timer_fired(probe)
            self.assertFalse(probe.started)
        self.assertIs(CameraManager.__dict__["initialize_ps4_camera"], orig_init)
        self.assertIs(CameraController.__dict__["_warmup_timer_fired"], orig_fired)

    def test_every_phone_server_singleton_is_stopped_and_fixed_ports_reported(self):
        import sensor.phone_camera as cam_mod
        import sensor.phone_controller as ctrl_mod
        import webapp.server as web_mod

        cam = _FakeRunningServer(0)
        ctrl = _FakeRunningServer(51234)
        web = _FakeRunningServer(8445)
        out = io.StringIO()
        with mock.patch.object(cam_mod, "_GLOBAL_PHONE_CAMERA_SERVER", cam), \
                mock.patch.object(ctrl_mod, "_GLOBAL_PHONE_CTRL_SERVER", ctrl), \
                mock.patch.object(web_mod, "_GLOBAL_PHONE_WEBAPP_SERVER", web), \
                contextlib.redirect_stdout(out):
            with _runner()._isolated_test_environment():
                pass
        self.assertEqual((cam.stop_calls, ctrl.stop_calls, web.stop_calls), (1, 1, 1))
        report = out.getvalue()
        self.assertIn("[HERMETIC] WARNING", report)
        self.assertIn("8445", report)
        self.assertNotIn("51234", report)


if __name__ == "__main__":
    unittest.main()
