"""Diagnostics for the frozen 128-endpoint confirmation table, without running SimAI."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
import random

import pandas as pd

from .lab import ROOT, render
from .layout_audit import compare_raw, verify
from .portfolios import (OUT, cases, conflicts, lanes, layouts, nearest, schedule,
                         topology, wire_cost)
from .study import digest, sha

SOURCE = OUT / 'portfolio_confirm.csv'
TABLE = OUT / 'portfolio_controls.csv'
DOC = ROOT / 'docs/layout_controls.md'
RULE = 'fast_dense'
ARMS = ('plain', 'best', 'lane_only', 'auto')


def random_diagnostic(net, seed, method):
    """Replay the eight draws, retaining ties at the precision used by the policy."""
    if method not in ('sample', 'random'):
        raise ValueError('unknown random search')
    rng = random.Random(seed + 30301)
    leaves = list(range(net.leaves))
    draws = []
    for _ in range(8):
        if method == 'sample':
            draws.append([rng.sample(leaves, net.leaves)] * 4)
        else:
            draws.append([rng.sample(leaves, net.leaves) for _ in range(4)])
    costs = [wire_cost(net, x, RULE) for x in draws]
    selected = costs.index(min(costs))
    if draws[selected] != lanes(net, seed, method, RULE):
        raise ValueError('random search differs from the frozen policy')
    return {method+'_distinct': len(set(costs)), method+'_minima': costs.count(min(costs)),
            method+'_pick': selected}


def score(net, order):
    """Primary exposed rounds and secondary mixed pairs, weighted by message size."""
    bad = conflicts(net, order)
    return (sum(1 << j for j, n in enumerate(reversed(bad)) if n),
            sum(n << j for j, n in enumerate(reversed(bad))))


def kitor_diagnostic(net, seed):
    """Vary only the tie ordering, leaving the physical topology and the pivot fixed."""
    plans = layouts(net, seed)
    candidates = [nearest(net, seed + 10000*j) for j in range(32)]
    if candidates[0] != plans['kitor']:
        raise ValueError('first neighbor order must reproduce the confirmation case')
    values = [score(net, plan) for plan in candidates]
    winner = min(values)
    best = score(net, plans['best'])
    if best != min(score(net, plans[m]) for m in ('plain', 'group', 'pad', 'kitor', 'parity')):
        raise ValueError('best layout scoring changed')
    return dict(kitor_rounds=values[0][0], kitor_pairs=values[0][1],
                kitor32_rounds=winner[0], kitor32_pairs=winner[1], kitor32_pick=values.index(winner),
                best_rounds=best[0], best_pairs=best[1])


def check_plan(net, row):
    """Bind the method name to its QP input without reading a backend cache."""
    flows, meta = schedule(net, row.payload, row.mapping, RULE, {}, seed=row.seed)
    if digest(render(net, flows)) != row.input_sha:
        raise ValueError(f'input hash mismatch for {row.seed} {row.mapping}')
    compare_raw(row._asdict(), dict(**meta, qps=len(flows),
                                   checked=sum(f.src//4 != f.dst//4 for f in flows)))
    # A local QP has a lane placeholder in the workload but never traverses a spine.
    return Counter((f.step, -1 if f.src//4 == f.dst//4 else f.path, f.size) for f in flows)


def arm_effects(rows):
    t = {m: rows[m].span_us for m in ARMS}
    def gain(a, b):
        return 100*(1-t[b]/t[a])
    return dict(**{m+'_us': t[m] for m in ARMS},
                plain_qps=rows['plain'].qps, best_qps=rows['best'].qps,
                lane_only_changed=int(rows['plain'].input_sha != rows['lane_only'].input_sha),
                auto_changed=int(rows['best'].input_sha != rows['auto'].input_sha),
                plain_to_best_pct=gain('plain', 'best'), plain_to_lane_only_pct=gain('plain', 'lane_only'),
                best_to_auto_pct=gain('best', 'auto'), lane_only_to_auto_pct=gain('lane_only', 'auto'),
                interaction_us=round((t['best']-t['auto']) - (t['plain']-t['lane_only']), 3))


def diagnose(data):
    verify(data, cases('confirm'))
    out = []
    for (count, seed), g in data[data.rule == RULE].groupby(['count', 'seed']):
        net = topology(128, int(count), 25, int(seed))
        rows = {r.mapping: r for r in g.itertuples(index=False)}
        profiles = {m: check_plan(net, row) for m, row in rows.items()}
        for a, b in [('plain', 'lane_only'), ('best', 'auto')]:
            if profiles[a] != profiles[b]:
                raise ValueError('rotation changed the per-round spine and QP size distribution')
        out.append(dict(count=count, seed=seed, rule=RULE,
                        **random_diagnostic(net, int(seed), 'sample'),
                        **random_diagnostic(net, int(seed), 'random'),
                        **kitor_diagnostic(net, int(seed)), **arm_effects(rows)))
    return out


def csv_text(records):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def markdown(records, source_hash):
    ties, nearest_scores, effects = [], [], []
    for c, g in pd.DataFrame(records).groupby('count'):
        def tie_count(name):
            n = g[name+'_minima']
            return f'{sum(n==8)} / {sum((1<n)&(n<8))} / {sum(n==1)}'

        def average(name):
            return f"{g[name+'_rounds'].mean():.2f} · {g[name+'_pairs'].mean():.2f}"

        primary = g.kitor32_rounds < g.best_rounds
        secondary = (g.kitor32_rounds == g.best_rounds) & (g.kitor32_pairs < g.best_pairs)
        ties.append(f"| {c} | {tie_count('sample')} | {tie_count('random')} |")
        nearest_scores.append(f"| {c} | {average('kitor')} | {average('kitor32')} | {average('best')} | "
                              f"{primary.sum()} / {secondary.sum()} |")
        effects.append(f'| {c} | {g.plain_to_best_pct.mean():.2f}% | {g.plain_to_lane_only_pct.mean():.2f}% | '
                       f'{g.best_to_auto_pct.mean():.2f}% | {g.lane_only_to_auto_pct.mean():.2f}% | '
                       f'{g.lane_only_changed.sum()} / {g.auto_changed.sum()} | {g.interaction_us.mean():+.2f} |')
    lines = '\n'.join
    return f"""# 机架映射的对照强度与四组消融

[逐种子记录](../results/diversity/portfolio_controls.csv)取自[独立复验表](../results/diversity/portfolio_confirm.csv)。固定 128 端点、每叶 4 个端点、4 个脊、每端点 4 MiB、慢上联 25 Gbit/s、快路径均分（`fast_dense`）。每档各有 12 个种子，8301–8312，同种子的四档拓扑嵌套。以下是[冻结协议](layout_protocol.md)完成后的补充诊断，不增加独立观测。

## 八次随机搜索有多少次能区分候选

按[原始算法](../src/portfolios.py)重放两种搜索。`sample` 每次抽一份全叶排列供四个分片共用，`random` 每次独立抽四份。每个单元格按**八个全平 / 部分并列最小 / 唯一最小**给出种子数。只比较连续上联序列化代价 `wire_cost`，沿用原有 13 位小数精度。

| 慢叶 | 统一随机 sample | 独立随机 random |
|---|---|---|
{lines(ties)}

32 个慢叶时，两种搜索都容易遇到最坏端口负荷相同的候选。全平时取首个候选，八次搜索就等价于只用第一份随机计划。评分相同的候选仍可能有不同的包级耗时。衡量分片换位的增量，应优先比较同一基础排列上的 `best` 与 `auto`。表中 `*_distinct` 记录不同评分数，`*_minima` 记录并列最小数，`*_pick` 从 0 编号。

## 近邻重排对平局顺序是否敏感

保留 [Kitor 算法 4.2](https://queensu.scholaris.ca/server/api/core/bitstreams/0e07c19d-be4b-46e8-9338-48e2172c689c/content#page=85) 的低位优先异或伙伴和每分配两个伙伴更新参考点的顺序。这里在叶上适配，固定叶 0，用双端瓶颈速率和的倒数表示距离。固定原拓扑，改变等距物理叶的优先级。第 j 次调用 `nearest(net, seed + 10000*j)`，j 从 0 到 31，函数内再加 20000 初始化洗牌。首个排列即已运行的 `kitor`。

各候选按与 `best` 相同的两项拓扑分数依次取最小值。五轮跨叶折半权重依次为 16、8、4、2、1，镜像加倍不再重复。对存在异向慢叶对的轮次累加权重得到第一项（最多 31），将各轮异向**无向叶对数**乘权重后相加得到第二项。表中是两个分数的跨种子均值，最后一列为重抽后胜过 `best` 的种子数。

| 慢叶 | 原近邻 | 32 次择优 | best | 第一项更小 / 第一项相同且第二项更小 |
|---|---|---|---|---|
{lines(nearest_scores)}

16 个慢叶时，改变平局顺序仍未达到 `best` 消除全部异向对的效果。32 个慢叶时，重抽可进一步减少加权异向对数。**32 次择优仅计算拓扑分数，未运行新的 SimAI 实验**，无法据此判断耗时。结果也不覆盖其他起始叶、距离定义或近邻搜索策略。

## 在两种基础排列上分别启用换位

四组均使用原表中的 SimAI 网络耗时。原序为 `plain`，统一择序为 `best`，两者分别启用按估计选择是否换位的规则后得到 `lane_only` 和 `auto`。每列先按种子算 100 × (1 − 目标耗时 / 对照耗时)，再取均值。正数表示变快。计划未变的配对按零差计入。

| 慢叶 | 原序→择序 | 原序→仅换位 | 择序→组合 | 仅换位→组合 | 计划改变次数（原序 / 择序） | 换位节省量之差（µs） |
|---|---|---|---|---|---|---|
{lines(effects)}

最后一列按种子计算 (best − auto) − (plain − lane_only) 的耗时差再取均值。16 个慢叶时，择序已经消除异向对，换位在择序上没有增量。32 个慢叶时，在择序上加入换位比在原序上加入换位平均节省更多时间。两边实际换位的种子可不同，表中衡量的是两种条件决策的差异，无法推断强制换位的效果。各列降幅也不能直接相加。

每个种子中，两组换位前后按轮次、脊编号和 QP 净荷大小统计的计划条数分布均相同。表中 `plain_qps` 也适用于 `lane_only`，`best_qps` 也适用于 `auto`。择序本身可以改变 QP 数，物理端点、端口与确认包返回路径也可能不同。

## 复算

在仓库根目录运行 `python3 -m src.layout_controls` 逐字核对本页与 CSV，加 `--write` 可重新生成。运行 `python3 -m pytest -q tests/test_layout_controls.py` 检查边界情形。

[复算脚本](../src/layout_controls.py)检查原表的 624 行设计和配对，重建 384 条快路径计划，校验输入摘要、QP 数和布局字段。它只读取汇总表，不能独立核实原始完成时间或实际转发。逐 QP 审计另见 [layout_audit.py](../src/layout_audit.py) 的 `--raw` 选项。

原表 SHA-256 为 `{source_hash}`。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate the CSV and documentation')
    args = parser.parse_args()
    records = diagnose(pd.read_csv(SOURCE, float_precision='round_trip'))
    files = {TABLE: csv_text(records), DOC: markdown(records, sha(SOURCE))}
    for path, contents in files.items():
        if args.write:
            path.write_text(contents, encoding='utf-8')
        elif path.read_bytes() != contents.encode('utf-8'):
            raise ValueError(f'outdated controls in {path.name}')
    print(f'{len(records)} paired layout cases, {len(files)} files', 'written' if args.write else 'checked')


if __name__ == '__main__':
    main()
