#!/usr/bin/env bash
# Record the v2.6.0 demo: vhs if installed, else asciinema, else install hints.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v vhs >/dev/null; then
  exec vhs demo/record_v260_demo.tape
elif command -v asciinema >/dev/null; then
  echo "vhs not found; falling back to asciinema (run the 4 demo commands, then exit)."
  exec asciinema rec demo/kvhawk_v260_demo.cast
else
  cat >&2 <<'MSG'
Neither vhs nor asciinema found. Install one:
  vhs:        brew install vhs   |  go install github.com/charmbracelet/vhs@latest  (needs ttyd + ffmpeg)
  asciinema:  pipx install asciinema  |  brew install asciinema
MSG
  exit 1
fi
