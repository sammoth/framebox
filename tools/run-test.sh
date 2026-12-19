#!/bin/zsh
# Runs Framebox invisibly (transparent, click-through window) with scripted actions; snapshots go to $3.
# usage: run-test.sh "<FRAMEBOX_OPEN paths>" "<FRAMEBOX_TEST_ACTIONS>" <snap dir> <log>
ROOT="${0:A:h:h}"
# never run alongside a Framebox the user has open (shared GPU, shared preferences)
if pgrep -x Framebox >/dev/null; then print "Framebox is already running (pid $(pgrep -x Framebox | tr '\n' ' ')); not starting a test instance"; exit 2; fi
mkdir -p "$3"
FRAMEBOX_NO_ACTIVATE=1 FRAMEBOX_INVISIBLE=1 FRAMEBOX_OPEN="$1" FRAMEBOX_TEST_ACTIONS="$2" FRAMEBOX_SNAP_DIR="$3" \
    "$ROOT/dist/Framebox.app/Contents/MacOS/Framebox" >| "$4" 2>&1
