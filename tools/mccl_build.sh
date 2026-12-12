#!/usr/bin/env bash
# Build the authors' exact tagged tree, redirecting only log and trace paths.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_TERMINAL_PROMPT=0
mkdir -p build
if [[ ! -d build/mccl/.git ]]; then
  git -c http.version=HTTP/1.1 clone --depth 1 --single-branch --branch conext26-ae-v1 \
    https://github.com/NetMeasurements-Team/SimAI.git build/mccl
fi
cd build/mccl
[[ "$(git rev-parse HEAD)" == 3808dd2e0a2dc9d17b4e22a2cad5653061419102 ]]
git -c http.version=HTTP/1.1 submodule update --init --depth=1 --jobs 2 SimCCL ns-3-alibabacloud
[[ "$(git -C SimCCL rev-parse HEAD)" == 99b2f3874ace45ca34257a941b05091f05c244e9 ]]
[[ "$(git -C ns-3-alibabacloud rev-parse HEAD)" == 0ebcacb3f2df2040485f297a39bfb181b7f7de8e ]]
python3 - <<'PY'
from pathlib import Path
base=Path.cwd()/'isolated'
if any(c.isspace() for c in str(base)):raise ValueError('artifact requires a whitespace-free path')
for rel in ('scripts/build.sh','astra-sim-alibabacloud/inputs/config/SimAI.conf',
            'SimCCL/src/mock/v2.30/MockNcclLog.h'):
    file=Path(rel)
    text=file.read_text()
    if '/etc/astra-sim' in text:
        file.write_text(text.replace('/etc/astra-sim',str(base)))
    elif str(base) not in text:
        raise ValueError('unrecognized path in '+rel)
# The upstream CMake excludes "/build/" anywhere in absolute paths, including
# our parent workspace. Export the same files with the exclusion applied to
# paths *relative* to astra-sim. Never replace or modify an existing source.
src=Path('astra-sim-alibabacloud/astra-sim').resolve()
dst=Path('ns-3-alibabacloud/simulation/src/applications/astra-sim')
if 'build' in src.parts:
    for f in src.rglob('*'):
        rel=f.relative_to(src)
        if (f.suffix not in ('.cc','.h','.hh') or 'build' in rel.parts
                or 'network_frontend' in rel.parts):continue
        link=dst/rel
        link.parent.mkdir(exist_ok=True,parents=True)
        if not link.is_symlink():link.symlink_to(f)
        if link.resolve()!=f:raise ValueError('unexpected build link')
PY
# Optional private unpack of the system libxml2-dev package.
deps="$(realpath -m ../mccl-deps)/usr"
if [[ -e "$deps/include/libxml2/libxml/parser.h" ]]; then
  export CPATH="$deps/include${CPATH:+:$CPATH}"
  export CMAKE_INCLUDE_PATH="$deps/include"
  export CMAKE_LIBRARY_PATH="$deps/lib/x86_64-linux-gnu"
fi
bash scripts/build.sh -c ns3 -j "${JOBS:-2}"
test -x bin/SimAI_simulator
sha256sum bin/SimAI_simulator
