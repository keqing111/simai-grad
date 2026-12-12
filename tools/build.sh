#!/usr/bin/env bash
# Mirrors SimAI's build/astra_ns3/build.sh staging, without writing into SimAI-clean or /etc.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
root=$PWD
simai=$(realpath "${SIMAI_SOURCE:-../SimAI-clean}")
variant="build/verified"
[[ ${STOCK:-0} == 1 ]] && variant=build
sim=$root/$variant/simulation
front=$simai/astra-sim-alibabacloud/astra-sim
if [[ ! -e "$sim/.prepared" ]]; then
    mkdir -p "$root/$variant" "$root/bin"
    cp -a "$simai/ns-3-alibabacloud/simulation" "$root/$variant/"
    cp -a "$front" "$sim/src/applications/"
    mkdir -p "$sim/src/applications/SimCCL/mock"
    cp -a "$simai/SimCCL/src/mock/v2.30/." "$sim/src/applications/SimCCL/mock/"
    cp "$front"/network_frontend/ns3/{AstraSimNetwork.cc,*.h} "$sim/scratch/"
    (git -C "$simai" rev-parse HEAD; git -C "$simai" submodule status) > "$root/$variant/source.txt"
    touch "$sim/.prepared"
fi
cd "$sim"
if [[ ${STOCK:-0} != 1 ]]; then
    python3 "$root/tools/compat.py" "$simai" "$sim"
fi
targets=(scratch_AstraSimNetwork)
if [[ -f "$root/src/replay.h" ]]; then
    for header in "$root/src/"*.h; do
        cmp -s "$header" "scratch/$(basename "$header")" || cp "$header" scratch/
    done
    python3 "$root/tools/patch.py" "$simai" "$sim"
    targets+=(scratch_SimAIReplay)
fi
if [[ ! -f cmake-cache/CMakeCache.txt ]] || [[ ${RECONFIGURE:-0} == 1 ]]; then
    ./ns3 configure -d release --enable-asserts --enable-logs --disable-werror --enable-mtp \
      --enable-modules='applications,point-to-point,csma,internet,flow-monitor' -G Ninja
fi
cmake --build cmake-cache -j "${JOBS:-7}" --target "${targets[@]}"
for exe in "${targets[@]}"; do
    path=$(find build/scratch -maxdepth 1 -type f -name "*-${exe#scratch_}*" -executable | head -1)
    test -n "$path"
    ln -sfn "../$variant/simulation/$path" "$root/bin/${exe#scratch_}"
done
