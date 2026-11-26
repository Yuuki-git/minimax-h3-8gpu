#!/bin/bash
set -euo pipefail
here=$(cd -P -- "$(dirname -- "$0")" && pwd)
source "$here/env.sh"
offline=$("$SS5_BASE_PYTHON" -B -c 'import json, sys; print(int(bool(json.load(open(sys.argv[1]))["offline_inputs"])))' "$SS5_OPT_WORK/environment.json")
if [ "$offline" = 1 ]; then
  export GIT_ALLOW_PROTOCOL=file GIT_NO_LAZY_FETCH=1
fi
rm -f -- "$SS5_OPT_WORK/.built"
export TRITON_CACHE_MANAGER=triton_cache:WorkspaceCacheManager
mkdir -p -- "$SS5_OPT_WORK/codegen"
for kernel in adaln gate attention; do
  destination=$(mktemp -d -- "$SS5_OPT_WORK/codegen/$kernel.XXXXXXXX")
  PYTHONPATH="$ss5_entry/codegen:$PYTHONPATH" "$SS5_OPT_WORK/codegen-venv/bin/python" -B \
    "$ss5_entry/codegen/generate.py" --case "$kernel" --output "$destination" --prefix "$INFINI_ROOT" \
    2>&1 | tee "$destination/build.log"
done
unset TRITON_CACHE_MANAGER
bash "$here/build_native.sh"
touch "$SS5_OPT_WORK/.built"
echo "BUILD_OK=$SS5_OPT_WORK"
