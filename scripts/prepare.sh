#!/bin/bash
set -euo pipefail
here=$(cd -P -- "$(dirname -- "$0")" && pwd)
source "$here/env.sh"
"${SS5_VENDOR_PYTHON:-python3}" -B "$here/prepare.py" "$@"
if [ "${1:-}" = --offline ] || [[ "${1:-}" == --offline=* ]]; then
  export GIT_ALLOW_PROTOCOL=file GIT_NO_LAZY_FETCH=1
fi
cd -- "$SS5_OPT_WORK/src/xmake"
if [ ! -x "$SS5_OPT_WORK/deps/tools/bin/xmake" ]; then
  ./configure --prefix="$SS5_OPT_WORK/deps/tools"
  make -j 8
  make install
fi
echo "PREPARED=$SS5_OPT_WORK"
