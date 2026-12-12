#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")/.."
root=$PWD
simai=$(realpath "${SIMAI_SOURCE:-../SimAI-clean}")
mkdir -p runs/native
cd runs/native
ulimit -c 0
sed -e 's#/etc/astra-sim/simulation/##g' -e 's/^ENABLE_TRACE 1/ENABLE_TRACE 0/g' "$simai/astra-sim-alibabacloud/inputs/config/SimAI.conf" > SimAI.conf
for file in trace1.txt flow1.txt;do echo 0 > "$file";done
python3 "$simai/astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py" -topo Spectrum-X -g 8 -gps 4 -gt A100 -asn 4 -psn 2 -bw 100Gbps -apbw 100Gbps -nvbw 1600Gbps
cp "$simai/example/microAllReduce.txt" .
AS_SEND_LAT=3 AS_NVLS_ENABLE=0 timeout 120 "$root/bin/AstraSimNetwork" -t 1 -w ./microAllReduce.txt -n ./Spectrum-X_8g_4gps_100Gbps_A100 -c ./SimAI.conf > stdout.log 2>&1
tail -8 stdout.log
test -s llama_hpn7_fct.txt
wc -l llama_hpn7_fct.txt
