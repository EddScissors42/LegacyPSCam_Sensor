#!/bin/bash
# TEST 1: maps the macOS + "native" Legacy Lab (Wine wrapper) environment. Read-only: changes nothing.
# Usage:  bash 00_probe_env.sh ["/Applications/Legacy Lab.app"]
# Output: tools/macos_test_kit/results/mac_env.txt (also printed)

KIT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$KIT_DIR/results/mac_env.txt"
mkdir -p "$KIT_DIR/results"
exec > >(tee "$OUT") 2>&1

section() { echo; echo "===== $1 ====="; }

section "macOS / hardware"
sw_vers
uname -m
sysctl -n machdep.cpu.brand_string 2>/dev/null
sysctl -n hw.memsize 2>/dev/null | awk '{printf "RAM: %.1f GB\n", $1/1073741824}'
if [ "$(uname -m)" = "arm64" ]; then
  if /usr/bin/arch -x86_64 /usr/bin/true 2>/dev/null; then echo "Rosetta 2: installed"; else echo "Rosetta 2: NOT installed"; fi
fi

section "Python on macOS"
for py in python3 python3.12 python3.11 python3.10; do
  command -v "$py" >/dev/null && echo "$py -> $("$py" -c 'import sys,platform;print(sys.version.split()[0], platform.machine())')"
done

section "Locating the Legacy Lab app bundle"
APP="$1"
if [ -z "$APP" ]; then
  for root in /Applications "$HOME/Applications"; do
    while IFS= read -r exe; do
      APP="${exe%%.app/*}.app"; break 2
    done < <(find "$root" -maxdepth 9 -iname "legacy lab.exe" -path "*.app/*" 2>/dev/null)
  done
fi
if [ -z "$APP" ] || [ ! -d "$APP" ]; then
  echo "Legacy Lab .app NOT found automatically. Re-run with its path: bash 00_probe_env.sh \"/path/Legacy Lab.app\""
  exit 1
fi
echo "APP=$APP"
defaults read "$APP/Contents/Info" CFBundleIdentifier 2>/dev/null | sed 's/^/CFBundleIdentifier: /'
defaults read "$APP/Contents/Info" CFBundleExecutable 2>/dev/null | sed 's/^/CFBundleExecutable: /'
defaults read "$APP/Contents/Info" CFBundleShortVersionString 2>/dev/null | sed 's/^/Version: /'

section "Wrapper type (folder names give it away)"
ls -1 "$APP/Contents" 2>/dev/null
find "$APP/Contents" -maxdepth 3 -iname "*wineskin*" -o -maxdepth 3 -iname "*kegworks*" -o -maxdepth 3 -iname "*sikarugir*" \
     -o -maxdepth 3 -iname "*crossover*" -o -maxdepth 3 -iname "*wswine*" -o -maxdepth 3 -iname "*gptk*" 2>/dev/null | head -20

section "Wine binaries inside the bundle"
find "$APP" \( -name wine -o -name wine64 -o -name wineserver -o -name wine64-preloader -o -name wineloader \) -type f 2>/dev/null | while read -r b; do
  echo "$b"; file "$b" | sed 's/^/   /'
done
WINE_BIN="$(find "$APP" \( -name wine64 -o -name wine \) -type f -perm -u+x 2>/dev/null | head -1)"
echo "WINE_BIN=$WINE_BIN"
[ -n "$WINE_BIN" ] && "$WINE_BIN" --version 2>&1 | head -1 | sed 's/^/wine --version: /'

section "Wine prefix (folder that holds drive_c)"
PREFIX_DIR="$(find "$APP" -maxdepth 6 -type d -name drive_c 2>/dev/null | head -1)"
PREFIX_DIR="${PREFIX_DIR%/drive_c}"
echo "WINEPREFIX=$PREFIX_DIR"
[ -n "$PREFIX_DIR" ] && find "$PREFIX_DIR/drive_c" -maxdepth 6 -iname "legacy lab.exe" 2>/dev/null | sed 's/^/game exe: /'
[ -n "$PREFIX_DIR" ] && find "$PREFIX_DIR/drive_c" -maxdepth 6 -iname "kinect20.dll" 2>/dev/null | sed 's/^/Kinect20.dll present: /'
[ -n "$PREFIX_DIR" ] && grep -h -A3 -i "DllOverrides" "$PREFIX_DIR/user.reg" 2>/dev/null | head -20

section "How the bundle launches the game (env vars, overrides, D3D layer)"
for f in "$APP"/Contents/MacOS/* "$APP"/Contents/Resources/*.plist "$APP"/Contents/*.plist; do
  [ -f "$f" ] || continue
  if file "$f" | grep -qi "text"; then
    echo "--- $f"; grep -E -i "WINE|DLL|DXVK|D3DM|METAL|MSYNC|ESYNC|prefix|exe|arch" "$f" | head -40
  else
    echo "--- $f ($(file -b "$f" | cut -c1-60))"
  fi
done

section "Code signature (changing files inside the .app may break it)"
codesign -dv --verbose=2 "$APP" 2>&1 | head -12
spctl -a -vv "$APP" 2>&1 | head -3

section "Cameras macOS sees"
system_profiler SPCameraDataType 2>/dev/null | sed -n '1,40p'
section "USB: PlayStation 4 Camera (VID 0x05a9)?"
system_profiler SPUSBDataType 2>/dev/null | grep -i -B2 -A8 "05a9\|omnivision\|USB Camera-OV580" | head -30

echo
echo "Saved to $OUT"
echo "Next: export these two for the other steps:"
echo "  export WINE=\"$WINE_BIN\""
echo "  export WINEPREFIX=\"$PREFIX_DIR\""
