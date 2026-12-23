"""
OPTIONAL TEST 6: PlayStation 4 Camera (OV580) on macOS through libusb (no driver install on macOS).

Steps, each reported to results/ps4cam_probe_log.txt:
  1. find the camera: 05A9:0580 = boot loader (needs firmware), 05A9:058B / 058A = streaming firmware
  2. if in boot loader: upload the OV580 firmware exactly like sensor/ps4_backend/firmware_manager.py
     (vendor OUT 0x40 / bRequest 0x00, 512-byte chunks from wIndex 0x0014, then 0x5B to 0x2200/0x8018),
     then wait for it to come back as 058B
  3. dump every configuration / interface / alternate setting / endpoint (needed to write the streamer)
  4. --led: turn the front LED on for 3 s (OV580 register 0x2706 via bRequest 0xA4, as usb_device.set_led)

The video stream itself is NOT done here: porting sensor/ps4_backend/frame_streamer.py + usb_device.py
(UVC probe/commit + isochronous reads + depacketizer) to libusb is the follow-up work, using the dump.

Needs: `brew install libusb` and `pip install pyusb`. Firmware: put firmware.bin next to this script,
or allow the download (--download) from the URLs pinned in sensor/ps4_backend/constants.py; it is
accepted only if its size, SHA-1 and SHA-256 match the pinned values.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lpsc_kit_common import KIT_DIR, REPO_ROOT  # noqa: E402

LOG = KIT_DIR / "results" / "ps4cam_probe_log.txt"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_constants():
    """sensor/ps4_backend/constants.py is plain Python: load it alone (the package imports WinUSB)."""
    path = REPO_ROOT / "sensor" / "ps4_backend" / "constants.py"
    spec = importlib.util.spec_from_file_location("lpsc_ps4_constants", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_camera(usb_core, C):
    for pid in C.PS4_ALL_PIDS:
        dev = usb_core.find(idVendor=C.VID_OMNIVISION, idProduct=pid)
        if dev is not None:
            return dev, pid
    return None, None


def get_firmware(C, allow_download: bool) -> bytes | None:
    def valid(data: bytes) -> bool:
        return (len(data) == C.FIRMWARE_SIZE
                and hashlib.sha1(data).hexdigest() == C.FIRMWARE_SHA1
                and hashlib.sha256(data).hexdigest() == C.FIRMWARE_SHA256)

    for p in (HERE / C.FIRMWARE_FILENAME, KIT_DIR / C.FIRMWARE_FILENAME):
        if p.exists() and valid(p.read_bytes()):
            log(f"firmware: using {p}")
            return p.read_bytes()
    if not allow_download:
        log("firmware.bin not found next to the script (use --download to fetch the pinned file)")
        return None
    for url in C.FIRMWARE_DOWNLOAD_URLS:
        try:
            data = urllib.request.urlopen(url, timeout=15).read(C.FIRMWARE_SIZE + 65536)
            if valid(data):
                (HERE / C.FIRMWARE_FILENAME).write_bytes(data)
                log(f"firmware: downloaded and verified from {url}")
                return data
            log(f"firmware: {url} failed the SHA-1/SHA-256 check, rejected")
        except Exception as exc:
            log(f"firmware: {url} failed: {exc}")
    return None


def upload_firmware(dev, C, fw: bytes) -> bool:
    index, value = C.FW_BASE_INDEX, 0
    for pos in range(0, len(fw), C.FW_CHUNK_SIZE):
        chunk = fw[pos:pos + C.FW_CHUNK_SIZE]
        n = dev.ctrl_transfer(C.FW_REQ_TYPE_VENDOR_OUT, C.FW_REQ_UPLOAD, value, index, chunk, timeout=2500)
        if n != len(chunk):
            log(f"upload: chunk at {pos} wrote {n}/{len(chunk)}")
            return False
        if value + len(chunk) > 0xFFFF:
            index += 1
        value = (value + len(chunk)) & 0xFFFF
    try:  # the camera drops off USB right away to re-enumerate: an error here is expected
        dev.ctrl_transfer(C.FW_REQ_TYPE_VENDOR_OUT, C.FW_REQ_UPLOAD, C.FW_REBOOT_VALUE, C.FW_REBOOT_INDEX,
                          bytes([C.FW_REBOOT_BYTE]), timeout=1000)
    except Exception as exc:
        log(f"upload: reboot request returned {exc.__class__.__name__} (expected while it re-enumerates)")
    return True


def dump_descriptors(dev) -> None:
    import usb.util

    log(f"device {dev.idVendor:04x}:{dev.idProduct:04x} bcdUSB={dev.bcdUSB:#06x} speed={getattr(dev, 'speed', '?')}")
    for cfg in dev:
        log(f" config {cfg.bConfigurationValue}: {cfg.bNumInterfaces} interfaces")
        for intf in cfg:
            log(f"  interface {intf.bInterfaceNumber} alt {intf.bAlternateSetting} class={intf.bInterfaceClass:#04x}"
                f" subclass={intf.bInterfaceSubClass:#04x} endpoints={intf.bNumEndpoints}")
            for ep in intf:
                kind = {0: "control", 1: "isochronous", 2: "bulk", 3: "interrupt"}[usb.util.endpoint_type(ep.bmAttributes)]
                log(f"    ep {ep.bEndpointAddress:#04x} {kind} wMaxPacketSize={ep.wMaxPacketSize:#06x}"
                    f" bInterval={ep.bInterval}")


def set_led(dev, C, on: bool) -> bool:
    payload = bytearray(12)
    payload[0] = C.OV580_WRITE_MODE
    payload[8] = C.OV580_LED_REG & 0xFF
    payload[9] = (C.OV580_LED_REG >> 8) & 0xFF
    payload[10] = 1 if on else 0
    payload[11] = C.OV580_SUBADDR
    try:
        return dev.ctrl_transfer(0x40, C.OV580_REQ_SET_REGISTER, 0, 0, bytes(payload), timeout=1000) == 12
    except Exception as exc:
        log(f"led: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download the pinned firmware.bin if missing")
    ap.add_argument("--led", action="store_true", help="blink the front LED on for 3 s")
    args = ap.parse_args()
    log("=" * 70)
    try:
        import usb.core
    except ImportError:
        log("pyusb missing: brew install libusb && pip install pyusb")
        return 1
    C = load_constants()
    dev, pid = find_camera(usb.core, C)
    if dev is None:
        log("PS4 Camera not found on USB (VID 05A9). Check the cable/adapter (it needs USB 3).")
        return 1
    log(f"found PS4 Camera PID {pid:#06x} ({'boot loader' if pid == C.PID_BOOTLOADER else 'firmware running'})")
    if pid == C.PID_BOOTLOADER:
        fw = get_firmware(C, args.download)
        if fw is None:
            return 1
        if not upload_firmware(dev, C, fw):
            log("firmware upload FAILED")
            return 1
        log("firmware uploaded; waiting for the camera to come back...")
        for _ in range(40):
            time.sleep(0.25)
            dev, pid = find_camera(usb.core, C)
            if dev is not None and pid != C.PID_BOOTLOADER:
                break
        if dev is None or pid == C.PID_BOOTLOADER:
            log("camera did not come back with the streaming firmware")
            return 1
        log(f"camera is back as PID {pid:#06x}")
    dump_descriptors(dev)
    if args.led:
        log(f"led on: {set_led(dev, C, True)}")
        time.sleep(3)
        log(f"led off: {set_led(dev, C, False)}")
    log("Also run: system_profiler SPCameraDataType  (does macOS list it as a normal camera now?)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
