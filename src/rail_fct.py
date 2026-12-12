"""Check the MCCL Fail2 XML plans against per-message FCT records. Never run SimAI."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re
import shlex
import xml.etree.ElementTree as ET

from .rail_xml import describe, remap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mccl'
LOGS = ROOT / 'runs/mccl'
SRC = ROOT / 'build/mccl'
INPUTS = Path('astra-sim-alibabacloud/inputs')
FCT = SRC / 'isolated/simulation'
TABLE = OUT / 'rail_fct.csv'
DOC = ROOT / 'docs/rail_fct.md'
MIB = 1 << 20
PIECE = 512 << 10
OPS = ('ag', 'a2a')
FILES = {'ag': '1x2x8_MCCL_AG_Fail2.xml', 'a2a': 'MCCL_1x2x8_Fail2.xml'}
ORIGINAL = {'ag': '7b9ee658ea48cef302acbf940e3f67076e1e376ef0e43e217a0004dade0a1f85',
            'a2a': '5522594633b27c2b799a556083b1e35544b8f41873415e07ee8a9b29a86bc3c8'}
ADDRESS = {f'0b00{i:02x}01'.encode():i for i in range(16)}


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f, strict=True))


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True, order=True)
class Case:
    op: str
    rail: int
    plan: str
    service: str

    @property
    def workload(self):
        return self.op+'-2147483648_bytes'

    @property
    def xml(self):
        return INPUTS / 'msccl/mccl/failure_2/priority-9' / FILES[self.op]

    @property
    def suite(self):
        if self.rail == 0:
            return 'mccl'
        return 'transfer' if self.rail == 1 and self.plan == 'stale' else 'rails'

    @property
    def folder(self):
        if self.suite == 'mccl':
            return Path('E3-mccl') / self.workload / 'failure_2/mccl_reopt'
        if self.suite == 'transfer':
            variant = 'paper' if self.service == 'LIFO' else 'cross'
            return Path(f'{self.op}_rail1_{variant}_mccl_reopt')
        return Path(f'{self.op}_rail{self.rail}_{self.plan}_{self.service}')

    def trace_name(self, command=None):
        if self.suite == 'mccl':
            args = shlex.split(command or '')
            if len(args) < 3 or args[-2] != '-r' or args.count('-r') != 1:
                raise ValueError('missing E3 run identifier')
            stem = args[-1]
            if not re.fullmatch(r'native[0-9]+_e3_'+self.workload+'_failure_2_mccl_reopt', stem):
                raise ValueError('wrong E3 trace identifier')
        else:
            prefix = 'location_' if self.suite == 'transfer' else 'renamed_'
            stem = prefix+self.folder.name
        return stem+'.fct.txt'


def cases():
    for op in OPS:
        yield Case(op, 0, 'reference', 'LIFO')
        for k in range(1, 8):
            for service in (('LIFO', 'FIFO') if k == 1 else ('LIFO',)):
                for plan in ('stale', 'remap'):
                    yield Case(op, k, plan, service)


def index_tables(native, transfer, rails):
    """Bind each of 34 records to exactly one source row; reject duplicates or omissions."""
    result = {}

    def add(case, row, suite):
        if case.suite != suite:
            raise ValueError(f'wrong source table for {case}')
        if case in result or row['service'] != case.service or int(row['observed_ns']) <= 0:
            raise ValueError(f'duplicate or inconsistent row {case}')
        result[case] = row

    for row in native:
        if (row['failure_type'], row['algorithm']) != ('failure_2', 'mccl_reopt'):
            continue
        case = Case(row['workload'].split('-')[0], 0, 'reference', 'LIFO')
        if (case.op not in OPS or row['stage'] != 'E3-mccl' or row['workload'] != case.workload
                or row['schedule'] != str(case.xml.relative_to(INPUTS/'msccl'))):
            raise ValueError('wrong E3 experiment or XML')
        add(case, dict(row, service='LIFO'), 'mccl')
    for row in transfer:
        if (row['placement'], row['plan']) != ('rail1', 'mccl_reopt'):
            continue
        service = {'paper':'LIFO', 'cross':'FIFO'}.get(row['variant'])
        add(Case(row['collective'], 1, 'stale', service), row, 'transfer')
    for row in rails:
        if row['plan'] != 'healthy':
            add(Case(row['collective'], int(row['rail']), row['plan'], row['service']), row, 'rails')
    if set(result) != set(cases()) or len({v['binary_sha'] for v in result.values()}) != 1:
        raise ValueError('incomplete or mixed Fail2 comparison')
    return result


def plan_counts(data):
    """Expand each directed XML channel, including an extra local hop if PXN needs it."""
    blocks = describe(data)
    root = ET.fromstring(data)
    pieces = (1 << 31) // int(root.get('nchunksperloop')) // PIECE
    counts = Counter()
    for gpu in root:
        src = int(gpu.get('id'))
        for tb in gpu:
            peer, channel = int(tb.get('send')), int(tb.get('chan'))
            if peer < 0:
                continue
            n = sum(int(s.get('cnt')) for s in tb)*pieces
            u = src
            if src//8 != peer//8:
                u = (src//8)*8 + peer%8
                if u != src:
                    counts[src, u, channel] += n
            counts[u, peer, channel] += n
    return counts, blocks


def standalone(u, v, rail):
    """FCT column 8 for this exact fabric: two hops, 9,000 B payload, 52 B headers."""
    if u//8 == v//8:
        rates, prop = (2880, 2880), 25
    else:
        if u%8 != v%8:
            raise ValueError('inter-node message skips PXN alignment')
        rates, prop = (50 if u%8 == rail else 400, 400), 500
    total = PIECE + ((PIECE+8999)//9000)*52
    rtt = 4*prop + sum(9000*8//rate for rate in rates)
    return rtt + total*8//min(rates)


def profile(counts):
    # FCT has ports but no channel names. Compare per directed pair and QP message count.
    return sorted((u, v, n) for (u, v, _), n in counts.items())


def volumes(counts):
    tx, rx, cross = ([0]*16 for _ in range(3))
    for (u, v, _), n in counts.items():
        tx[u] += n*PIECE
        rx[v] += n*PIECE
        if u//8 != v//8:
            cross[u] += n*PIECE
    return tx, rx, cross


def scan(stream, expected, rail, stop_ns, report_ns):
    """One pass, retaining O(QPs) state. Reused QPs share the original creation time."""
    counts = Counter()
    launches, last = {}, {}
    after_report = 0
    hasher = sha256()
    baseline = {(u, v): str(standalone(u, v, rail)).encode() for u, v, _ in expected}
    for line in stream:
        hasher.update(line)
        a, b, sport, dport, size, start, elapsed, ref = line.split()
        u, v = ADDRESS.get(a), ADDRESS.get(b)
        if ((u, v) not in baseline or dport != b'100' or size != b'524288'
                or ref != baseline[u, v]):
            raise ValueError('unexpected FCT pair, size, port or standalone time')
        key = (u, v, int(sport))
        t = int(start)
        end = t + int(elapsed)
        if (t <= 0 or end <= t or launches.setdefault(key, t) != t
                or last.get(key, 0) >= end):
            raise ValueError('inconsistent start or non-increasing per-QP ACK time')
        after_report += end > report_ns
        counts[key] += 1
        last[key] = end

    if profile(counts) != profile(expected):
        raise ValueError('XML channel and completed QP message profiles disagree')
    ports = defaultdict(set)
    for u, v, port in counts:
        ports[u, v].add(port)
    if any(p != set(range(10000, 10000+len(p))) for p in ports.values()):
        raise ValueError('unexpected source port sequence')
    last_ack = max(last.values())
    slow_ack = max((t for (u,v,_),t in last.items() if {u,v} == {rail, rail+8}), default=0)
    if last_ack != stop_ns:
        raise ValueError('FCT final ACK and simulator stop disagree')
    tx, rx, cross = volumes(counts)
    return dict(messages=sum(counts.values()), qps=len(counts), total_bytes=sum(tx),
                cross_bytes=sum(cross), first_qp_ns=min(launches.values()),
                last_ack_ns=last_ack, slow_last_ack_ns=slow_ack, after_rank0=after_report,
                slow_tx_bytes=cross[rail], slow_rx_bytes=cross[rail+8],
                tx_bytes=tx, rx_bytes=rx, cross_tx_bytes=cross,
                qp_profile_sha=digest(repr(profile(counts)).encode()), fct_sha=hasher.hexdigest())


def check_log(log, case, stop, tx, rx):
    """Check the independently printed per-rank send/receive counters and both clocks."""
    match = re.findall(r'Found matching MSCCL XML algorithm for Group#0 \(TP\): (.+)', log)
    coll = 'allgather' if case.op == 'ag' else 'alltoall'
    if (match != [str(case.xml)] or 'No matching MSCCL XML algorithm' in log
            or re.findall(r'Var is: scheduling-policy: ,val is: (\w+)', log) != [case.service]
            or re.findall(r'All messages finished\. Stopping simulation at time (\d+)\.', log) != [str(stop)]):
        raise ValueError('wrong plan, policy or stop time in run log')
    times = re.findall(r'all passes finished at time: (\d+), id of first layer: '+coll+r', id: 0\b', log)
    if len(times) != 1 or not 0 < int(times[0]) <= stop:
        raise ValueError('missing or inconsistent rank-0 report time')
    for statement, values in [('sent from', tx), ('received by', rx)]:
        records = re.findall('All data '+statement+r' node (\d+) is (\d+)', log)
        if sorted((int(i), int(v)) for i, v in records) != list(enumerate(values)):
            raise ValueError('XML and run log disagree on '+statement)
    return int(times[0])


def xml_at(case):
    original = (SRC/case.xml).read_bytes()
    if digest(original) != ORIGINAL[case.op]:
        raise ValueError('unexpected MCCL source plan')
    return remap(original, case.rail) if case.plan == 'remap' else original


def check_files(case, row, work, xml):
    if (work/'exit_code').read_text().strip() != '0' or (work/case.xml).read_bytes() != xml:
        raise ValueError('failed run or wrong working XML')
    if case.suite == 'mccl':
        command = (work/'command.txt').read_text()
        args = shlex.split(command)
        for opt, path in [('-w', 'workloads/single_collective/16_gpus/'+case.workload),
                          ('-n', 'topo/single_collective/1x2x8-failure_2'),
                          ('-c', 'config/SimAI.conf'), ('-s', 'system/mccl-failure_2.txt')]:
            if args.count(opt) != 1 or not args[args.index(opt)+1].endswith('/'+str(INPUTS/path)):
                raise ValueError('wrong E3 command input')
        return case.trace_name(command)
    for key in ('topo', 'system'):
        if digest((work/key).read_bytes()) != row[key+'_sha']:
            raise ValueError('changed '+key)
    return case.trace_name()


def audit_one(case, row):
    work = LOGS/case.suite/case.folder
    xml = xml_at(case)
    name = check_files(case, row, work, xml)
    fct = FCT/name
    if fct.is_symlink() or not fct.is_file():
        raise ValueError('missing or redirected trace '+name)
    log = (work/'run.log').read_bytes()
    if digest(log) != row['run_log_sha'] or row.get('xml_sha', digest(xml)) != digest(xml):
        raise ValueError('changed log or XML hash')
    expected, blocks = plan_counts(xml)
    stop = int(row['observed_ns'])
    tx, rx, _ = volumes(expected)
    report = check_log(log.decode(errors='replace'), case, stop, tx, rx)
    with fct.open('rb') as stream:
        result = scan(stream, expected, case.rail, stop, report)
    chunk = (32 if case.op == 'ag' else 128)*MIB
    if result['cross_tx_bytes'] != [n*chunk for n in blocks]:
        raise ValueError('cross-node TX mismatch')
    for k in ('tx_bytes', 'rx_bytes', 'cross_tx_bytes'):
        result[k] = ' '.join(map(str, result[k]))
    return dict(collective=case.op, rail=case.rail, plan=case.plan, service=case.service,
                suite=case.suite, observed_ns=stop, rank0_report_ns=report,
                stop_minus_rank0_ns=stop-report, xml_block_bytes=chunk,
                cross_tx_blocks=' '.join(map(str, blocks)), **result,
                xml_sha=digest(xml), run_log_sha=digest(log), binary_sha=row['binary_sha'], fct_name=name)


def verify(records, tables):
    """Offline consistency check. Only audit_one can attest raw FCT contents."""
    expected = list(cases())
    if len(records) != len(expected) or len(set(r['fct_name'] for r in records)) != len(expected):
        raise ValueError('missing or duplicate trace')
    original = {}
    for case, r in zip(expected, records, strict=True):
        source = tables[case]
        if (r['collective'], int(r['rail']), r['plan'], r['service'], r['suite']) != (
                case.op, case.rail, case.plan, case.service, case.suite):
            raise ValueError('wrong case or row order')
        for field in ('run_log_sha', 'binary_sha', 'xml_sha', 'fct_sha', 'qp_profile_sha'):
            if not re.fullmatch('[0-9a-f]{64}', r[field]) or r[field] != source.get(field, r[field]):
                raise ValueError('bad '+field)
        if case.plan != 'remap' and r['xml_sha'] != ORIGINAL[case.op]:
            raise ValueError('unexpected Fail2 XML')
        stem = r['fct_name'].removesuffix('.fct.txt')
        if case.trace_name('run -r '+stem) != r['fct_name']:
            raise ValueError('case and trace name disagree')
        t = int(source['observed_ns'])
        report = int(r['rank0_report_ns'])
        if (int(r['observed_ns']) != t or int(r['last_ack_ns']) != t or not 0 < report <= t
                or int(r['stop_minus_rank0_ns']) != t-report
                or not 0 < int(r['first_qp_ns']) < int(r['slow_last_ack_ns']) <= t
                or not int(report < t) <= int(r['after_rank0']) <= int(r['messages'])
                or (report == t and int(r['after_rank0']))):
            raise ValueError('inconsistent completion times')
        size, normal, messages, qps = (32, 8, 61440, 286) if case.op == 'ag' else (128, 9, 90112, 275)
        width = size*MIB
        light = case.rail if case.plan == 'remap' else 0
        blocks = [1 if i%8 == light else normal for i in range(16)]
        cross = [b*width for b in blocks]
        tx, rx = ([int(v) for v in r[k].split()] for k in ('tx_bytes', 'rx_bytes'))
        if (int(r['xml_block_bytes']) != width or int(r['qps']) != qps
                or int(r['messages']) != messages or int(r['total_bytes']) != messages*PIECE
                or [int(v) for v in r['cross_tx_blocks'].split()] != blocks
                or [int(v) for v in r['cross_tx_bytes'].split()] != cross
                or int(r['cross_bytes']) != sum(cross)
                or int(r['slow_tx_bytes']) != cross[case.rail]
                or int(r['slow_rx_bytes']) != cross[case.rail+8]
                or int(source.get('slow_gpu_send_blocks', blocks[case.rail])) != blocks[case.rail]):
            raise ValueError('wrong completed load')
        for values in (tx, rx):
            if (len(values) != 16 or sum(values) != messages*PIECE
                    or any(v < cross[i] or v % width for i, v in enumerate(values))):
                raise ValueError('inconsistent per-GPU volume')
        if case.plan == 'reference':
            original[case.op] = (tx, rx)
        else:
            for initial, observed in zip(original[case.op], (tx, rx)):
                v = initial.copy()
                for offset in (0, 8):
                    v[offset], v[offset+light] = v[offset+light], v[offset]
                if v != observed:
                    raise ValueError('GPU totals do not follow XML permutation')


def csv_text(records):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return f.getvalue()


def markdown(records):
    data = {(r['collective'], int(r['rail']), r['plan'], r['service']): r for r in records}
    digest_pairs = sum(data[op, 1, plan, 'LIFO']['fct_sha'] == data[op, 1, plan, 'FIFO']['fct_sha']
                       for op in OPS for plan in ('stale', 'remap'))
    def total(field):
        return sum(int(r[field]) for r in records)

    auth = ('https://github.com/NetMeasurements-Team/SimAI/blob/'
            '3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim')
    ns3 = auth+'/network_frontend/ns3'
    rows = []
    for op, label in [('ag','AllGather'), ('a2a','AllToAll')]:
        for k in range(1, 8):
            old, new = (data[op, k, plan, 'LIFO'] for plan in ('stale', 'remap'))
            def pair(field):
                return ' → '.join(f'{int(r[field])/1e6:.6f}' for r in (old, new))
            rows.append(f"| {label} | {k} | {pair('observed_ns')} | {pair('stop_minus_rank0_ns')} "
                        f"| {int(old['after_rank0']):,} → {int(new['after_rank0']):,} |")
    times = '\n'.join(rows)
    max_gap = max(records, key=lambda r: int(r['stop_minus_rank0_ns']))
    return f"""# 从 MCCL 的消息完成日志核对故障位置和出口负载

在[双机 16 卡的故障置换实验](rails_protocol.md)中，移动故障后继续使用为位置 0 优化的计划，称为错位。按相同的 GPU 置换规则调整该计划，称为重标记。下表汇总位置 1–7 的每次配对，使用作者的 2 GiB 名义输入。物理出口 k 是首台服务器上连接降速链路的 GPU。接收方向的净荷也有相同变化，双向分别计算。

| 集合 | 每个 XML 块 | 慢出口跨机发送块数 | 发送净荷 | 降幅 | 50 Gbit/s 单向净荷序列化下界 |
|---|---|---|---|---|---|
| AllGather | 32 MiB | 8 → 1 | 256 → 32 MiB | 87.50% | 42.950 → 5.369 ms |
| AllToAll | 128 MiB | 9 → 1 | 1,152 → 128 MiB | 88.89% | 193.274 → 21.475 ms |

**每种集合内的总传输量和 QP 数保持不变。** 重标记改变各物理出口承载的份额。下界只计指定方向的净荷，不能代替全网计时。下表是每次执行的总量，跨机栏合计两个方向，包含转发。仅发生在 GPU 本地的拷贝不会产生网络消息。

| 集合 | 每个 XML 块的 512 KiB 流水片 | 消息完成行 | 复用的 QP | 网络总净荷 | 其中跨机 |
|---|---|---|---|---|---|
| AllGather | 64 | 61,440 | 286 | 30 GiB | 3,648 MiB |
| AllToAll | 256 | 90,112 | 275 | 44 GiB | 16,384 MiB |

## 两个时刻分别说明什么

[作者工作负载代码]({auth}/workload/Workload.cc#L237-L252)仅由 rank 0 调用报告函数，打印 `all passes finished`。[网络前端]({ns3}/entry.h#L479-L494)在等待中的回调、消息和接收队列清空后打印 `All messages finished`。后一个时刻用于[三个来源组](../results/mccl)。在本次核对的 {len(records)} 份 FCT 文件中，逐行计算 QP 创建时刻加该行累计耗时，再取最大值，均与全网停止时刻逐纳秒一致。

最大的差距出现在 {max_gap['collective'].upper()}、位置 {max_gap['rail']}、{max_gap['plan']}。rank 0 在 {int(max_gap['rank0_report_ns']):,} ns 报告，全网在 {int(max_gap['observed_ns']):,} ns 停止，间隔 {int(max_gap['stop_minus_rank0_ns'])/1e6:.6f} ms。期间另有 {int(max_gap['after_rank0']):,} 行完成确认。这些记录无法区分其中有多少消息的净荷在报告时已经到达接收端。

### 逐位置复核

每格按错位 → 重标记列出。采用 LIFO，时长从仿真时钟零点计算。最后一列统计完成确认时刻严格晚于 rank 0 报告的记录数。

| 集合 | 位置 | 全网停止（ms） | 停止与报告的间隔（ms） | 晚于报告的消息数 |
|---|---|---|---|---|
{times}

## 记录来源与核对方法

[逐次核对表](../results/mccl/rail_fct.csv)覆盖 [E3 原始位置 0](../results/mccl/mccl.csv)的两次 Fail2 匹配、[位置 1](../results/mccl/transfer.csv)的四次错位以及[位移实验](../results/mccl/rails.csv)的 28 次错位或重标记。合计 {total('messages'):,} 条消息完成记录，逐运行累计 {total('qps'):,} 个 QP 和 {total('total_bytes')//(1<<30):,} GiB 网络净荷。位置 1 另有 FIFO 控制，四组调度次序对照中有 {digest_pairs} 组 FCT 摘要相同。这些记录属于已有实验，同一对称网络的各个位置不能当作独立随机重复。无退化计划、NCCL 等效计划和位置 0 的附加 FIFO 对照均不在核对范围。

1. E3 从对应工作目录的 `command.txt` 提取精确运行名，另外两组按实验键构造完整文件名。逐次检查退出码、运行日志摘要、算法路径、调度次序和 [Fail2 XML](rail_xml.md)。计算 XML 逐方向发送量时，若跨机收发两端本地编号不同，按 PXN 展开本地代理跳。这里的两份计划在重标记前后均为同编号跨机。
2. [前端发送流程]({ns3}/AstraSimNetwork.cc#L172-L180)与[通道复用逻辑]({ns3}/entry.h#L221-L267)按 GPU 对及通道分配 QP。FCT 记录源和目的地址、端口及消息大小。检查器按四元组识别 QP，逐 GPU 对比较各 QP 的消息条数分布与 XML 中各通道的流水片数。FCT 缺少通道 ID，无法唯一区分同一 GPU 对下发送量相同的两个通道。
3. 每个流水片固定 524,288 字节。核对每个 GPU 的收发总量与运行日志、XML 一致，核对跨机出口块数与慢出口双向字节。原始 FCT 第八列为独立序列化参考值。按两跳传播、9,000 字节净荷和每包 52 字节头部核对本地、健康和降速路径的参考值，依次为 1,614、12,907、87,996 ns。它只辅助核对拓扑，不能当作实测时长或逐包路由证据。
4. [作者的完成回调]({ns3}/entry.h#L546-L594)收到消息确认后写一行。复用 QP 的各行共用同一创建时刻，第七列从该时刻累计，不能对这一列直接求平均作为单条消息延迟。核对每个 QP 内的完成时间顺序，全局使用所有行的最大值。

表中 `tx_bytes`、`rx_bytes`、`cross_tx_bytes`、`cross_tx_blocks` 为按 GPU 0–15 排序的空格分隔向量。`slow_last_ack_ns` 记录慢链路双向中最后一条消息的确认时刻。`qp_profile_sha` 对每个物理 GPU 对下各 QP 的消息数进行排序后计算摘要。其余摘要对应 XML、FCT、运行日志和二进制文件。

## 复算

在项目根目录执行 `python3 -m src.rail_fct` 可核对公开表中的来源、数量、时间、负载和置换关系。执行 `python3 -m pytest -q tests/test_rail_fct.py` 可运行小型手工样例。两条命令均不调用仿真器。

原始文件保留在 `runs/mccl` 与 `build/mccl/isolated/simulation` 的本地运行副本中。已有同批日志时，执行 `python3 -m src.rail_fct --raw` 可逐行重算后与已发布表比较。在独立复跑副本内追加 `--write` 可为该批结果重新生成 CSV 和本页。不同复跑批次的运行名、日志摘要及二进制摘要可能变化。离线检查可验证表内约束及汇总，逐行确认必须使用原始日志。

核对表按 UTF-8 与 LF 序列化后的 SHA-256 为 `{digest(csv_text(records).encode())}`。

[核对脚本](../src/rail_fct.py) · [网络模型与实验边界](mccl_plan.md)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='store_true', help='read the original XML, logs and FCT files')
    parser.add_argument('--write', action='store_true', help='regenerate the audit table and note')
    opt = parser.parse_args()
    if opt.write and not opt.raw:
        parser.error('--write requires --raw')
    tables = index_tables(*(read(OUT/(name+'.csv')) for name in ('mccl', 'transfer', 'rails')))
    if opt.raw:
        records = []
        for case in cases():
            print(case, flush=True)
            records.append(audit_one(case, tables[case]))
        records = [{k:str(v) for k, v in r.items()} for r in records]
    else:
        records = read(TABLE)
    verify(records, tables)
    note = markdown(records)
    if opt.write:
        TABLE.write_text(csv_text(records), encoding='utf-8')
        DOC.write_text(note, encoding='utf-8')
    elif (opt.raw and records != read(TABLE)) or note != DOC.read_text(encoding='utf-8'):
        raise ValueError('different published audit')
    print('Verified', len(records), 'Fail2 traces' if opt.raw else 'published summaries')


if __name__ == '__main__':
    main()
