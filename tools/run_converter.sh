#!/usr/bin/env bash
# Run xml_to_usd.py using Kit's bundled OpenUSD (pxr) WITHOUT booting the
# simulator and WITHOUT pip-installing usd-core into Kit's python.
# The pxr package + its shared libs ship inside the omni.usd.libs extension.
set -euo pipefail
USDLIB=$(ls -d /isaac-sim/extscache/omni.usd.libs-*/ | head -1)
export PYTHONPATH="${USDLIB}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${USDLIB}bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd /quang/omniverse
exec /isaac-sim/python.sh xml_to_usd.py "$@"
