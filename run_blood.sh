#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v blood >/dev/null 2>&1; then
  echo "Install the Blood compiler first. See README.md." >&2
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "Create the Python environment first. See BLOOD.md." >&2
  exit 1
fi
export LIP_READ_HOME="${LIP_READ_HOME:-$PWD/.lip_read}"
export PATH="$PWD/.venv/bin:$PATH"
site_dir="$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_path('purelib'))")"
for lib_dir in "$site_dir/nvidia/cublas/lib" "$site_dir/nvidia/cudnn/lib"; do
  if [ -d "$lib_dir" ]; then
    export LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
exec blood run blood/launcher.blood -- "$@"
