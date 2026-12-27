"""
COM identity rules for the Legacy20 proxy objects (tools/Legacy20_x64.dll).

QueryInterface must succeed for IUnknown and for every interface an object implements, and fail with
E_NOINTERFACE for anything else. The proxy used to answer only IUnknown (and IKinectSensor on the sensor), so
QueryInterface(IID_IBodyFrameSource) on its own body frame source failed.

The probe runs in a child process: loading the DLL patches the host's KERNEL32 import table.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DLL_X64 = ROOT / "tools" / "Legacy20_x64.dll"
ABI_HEADER = ROOT / "tools" / "legacy20_src" / "kinect20_abi.h"
SDK_HEADER = Path(r"C:\Program Files\Microsoft SDKs\Kinect\v2.0_1409\inc\Kinect.h")

# Official IIDs from the Kinect for Windows SDK v2.0 (Kinect.h, 1409).
OFFICIAL_IIDS = {
    "IUnknown": "00000000-0000-0000-C000-000000000046",
    "IKinectSensor": "3C6EBA94-0DE1-4360-B6D4-653A10794C8B",
    "ICoordinateMapper": "8784DF2D-16B0-481C-A11E-55E70BF25018",
    "IBodyFrameSource": "BB94A78A-458C-4608-AC69-34FEAD1E3BAE",
    "IBodyFrameReader": "45532DF5-A63C-418F-A39F-C567936BC051",
    "IColorFrameSource": "57621D82-D8EE-4783-B412-F7E019C96CFD",
    "IMultiSourceFrameReader": "C0F6432B-9FFE-4AB3-A683-F37C72BBB158",
    "IFrameDescription": "21F6EFB7-EB6D-48F4-9C08-181A87BF0C98",
}

PROBE = textwrap.dedent(
    r"""
    import ctypes, json, sys, uuid

    dll = ctypes.WinDLL(sys.argv[1])
    iids = json.loads(sys.argv[2])
    dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    dll.GetDefaultKinectSensor.restype = ctypes.c_long

    def method(obj, index, *argtypes):
        vtbl = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
        return lambda *a: proto(vtbl[index])(obj, *a)

    def qi(obj, name):
        guid = (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(iids[name]).bytes_le)
        out = ctypes.c_void_p(0x1234)
        hr = method(obj, 0, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(guid), ctypes.byref(out))
        hr &= 0xFFFFFFFF
        if hr == 0:
            method(obj, 2)()  # Release the reference QueryInterface added
        return hr, out.value or 0

    def getter(obj, index):
        out = ctypes.c_void_p()
        hr = method(obj, index, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(out))
        assert hr == 0 and out.value, (index, hr)
        return out.value

    sensor = ctypes.c_void_p()
    assert dll.GetDefaultKinectSensor(ctypes.byref(sensor)) == 0 and sensor.value
    sensor = sensor.value
    body_source = getter(sensor, 12)       # IKinectSensor::get_BodyFrameSource
    mapper = getter(sensor, 18)            # IKinectSensor::get_CoordinateMapper
    body_reader = getter(body_source, 8)   # IBodyFrameSource::OpenReader
    multi = ctypes.c_void_p()
    hr = method(sensor, 17, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(0x20, ctypes.byref(multi))
    assert hr == 0 and multi.value
    color_source = getter(sensor, 10)      # IKinectSensor::get_ColorFrameSource
    frame_desc = getter(color_source, 9)   # IColorFrameSource::get_FrameDescription

    objects = {
        "IKinectSensor": sensor,
        "IBodyFrameSource": body_source,
        "ICoordinateMapper": mapper,
        "IBodyFrameReader": body_reader,
        "IMultiSourceFrameReader": multi.value,
        "IColorFrameSource": color_source,
        "IFrameDescription": frame_desc,
    }
    result = {}
    for own, ptr in objects.items():
        own_hr, own_ptr = qi(ptr, own)
        unk_hr, unk_ptr = qi(ptr, "IUnknown")
        other = "IColorFrameSource" if own != "IColorFrameSource" else "IBodyFrameSource"
        other_hr, other_ptr = qi(ptr, other)
        result[own] = {
            "own_hr": own_hr, "own_same": own_ptr == ptr,
            "unk_hr": unk_hr, "unk_same": unk_ptr == ptr,
            "other_hr": other_hr, "other_ptr": other_ptr,
        }
    print(json.dumps(result))
    """
)


@unittest.skipUnless(os.name == "nt" and ctypes.sizeof(ctypes.c_void_p) == 8, "64-bit Windows required")
class Legacy20QueryInterfaceTests(unittest.TestCase):
    def _probe(self) -> dict:
        import json

        self.assertTrue(DLL_X64.exists(), DLL_X64)
        proc = subprocess.run(
            [sys.executable, "-c", PROBE, str(DLL_X64), json.dumps(OFFICIAL_IIDS)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"probe failed:\n{proc.stderr}\n{proc.stdout}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_query_interface_succeeds_for_the_objects_own_interface(self):
        for iface, r in self._probe().items():
            with self.subTest(iface=iface):
                self.assertEqual(r["own_hr"], 0, f"QueryInterface(IID_{iface}) on its own object: {r['own_hr']:#x}")
                self.assertTrue(r["own_same"], "QueryInterface must hand back the same interface pointer")
                self.assertEqual(r["unk_hr"], 0)
                self.assertTrue(r["unk_same"], "IUnknown identity must be the object's own pointer")

    def test_query_interface_still_rejects_interfaces_the_object_does_not_implement(self):
        for iface, r in self._probe().items():
            with self.subTest(iface=iface):
                self.assertEqual(r["other_hr"], 0x80004002, f"expected E_NOINTERFACE, got {r['other_hr']:#x}")
                self.assertEqual(r["other_ptr"], 0)


class Legacy20IidTableTests(unittest.TestCase):
    """The IIDs compiled into the proxy match the official Kinect SDK v2.0 header."""

    _DEF = re.compile(
        r"KINECT20_DEFINE_IID\(\s*(\w+)\s*,\s*0x([0-9A-Fa-f]{8})u\s*,\s*0x([0-9A-Fa-f]{4})u\s*,"
        r"\s*0x([0-9A-Fa-f]{4})u\s*,((?:\s*0x[0-9A-Fa-f]{2}\s*,?){8})\)"
    )

    def _compiled_iids(self) -> dict:
        out = {}
        for name, d1, d2, d3, tail in self._DEF.findall(ABI_HEADER.read_text(encoding="utf-8")):
            b = [x[2:] for x in re.findall(r"0x[0-9A-Fa-f]{2}", tail)]
            out[name] = f"{d1}-{d2}-{d3}-{''.join(b[:2])}-{''.join(b[2:])}".upper()
        return out

    def test_iid_table_matches_known_official_values(self):
        compiled = self._compiled_iids()
        for name, iid in OFFICIAL_IIDS.items():
            if name == "IUnknown":
                continue
            with self.subTest(iface=name):
                self.assertEqual(compiled.get(name), iid)

    def test_iid_table_matches_the_installed_kinect_sdk_header(self):
        if not SDK_HEADER.exists():
            self.skipTest("Kinect for Windows SDK v2.0 header not installed")
        sdk = {
            name: guid.upper()
            for guid, name in re.findall(
                r'MIDL_INTERFACE\("([0-9A-Fa-f-]{36})"\)\s*\n\s*(\w+)\s*:\s*public IUnknown',
                SDK_HEADER.read_text(encoding="utf-8", errors="ignore"),
            )
        }
        compiled = self._compiled_iids()
        self.assertGreaterEqual(len(compiled), 30)
        for name, iid in compiled.items():
            with self.subTest(iface=name):
                self.assertEqual(iid, sdk.get(name))


if __name__ == "__main__":
    unittest.main()
