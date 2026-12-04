#!/usr/bin/env bash
# Clean-room reproduction check: copy the repo (tracked + new untracked files, minus big/reference dirs)
# into a fresh directory, build a fresh venv from requirements.txt, then run the tests and run_all.sh --quick.
# Usage: bash scripts/reproduce_check.sh   (from anywhere; run inside WSL/Linux)
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$HOME/repro_check/$(date +%Y%m%d_%H%M%S)"
export TMPDIR="$HOME/tmpgpu"; mkdir -p "$TMPDIR" "$DEST"
T0=$(date +%s)

echo "[copy] $SRC -> $DEST"
cd "$SRC"
git -c safe.directory='*' ls-files -co --exclude-standard \
  | grep -v -E '^(endhiran-simulator-reference|kalki-compare)/' \
  | while IFS= read -r f; do
      [ -f "$f" ] || continue
      sz=$(stat -c %s "$f"); [ "$sz" -gt 52428800 ] && { echo "  skip >50MB: $f"; continue; }
      printf '%s\0' "$f"
    done | tar --null -T - -cf - | tar -xf - -C "$DEST"

cd "$DEST"
declare -A RES
step() { # name, command...
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > "$DEST/_$name.log" 2>&1; then RES[$name]=PASS; else RES[$name]="FAIL (exit $?), see $DEST/_$name.log"; tail -n 15 "$DEST/_$name.log"; fi
}
step venv python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
step pip_install pip install -r requirements.txt
step pytest python -m pytest -q tests
step run_all_quick bash run_all.sh --quick

echo; echo "===== SUMMARY ($DEST) ====="
for k in venv pip_install pytest run_all_quick; do echo "$k: ${RES[$k]:-SKIPPED}"; done
echo "elapsed: $(( $(date +%s) - T0 )) s"
for k in venv pip_install pytest run_all_quick; do [ "${RES[$k]:-}" = PASS ] || exit 1; done
