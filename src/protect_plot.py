"""Rebuild the holdout figure solely from the released paired summary."""
from __future__ import annotations

import argparse
import csv
from html import escape

from .protect import OUT

GROUPS = (
    ('严格预留', ('base-static', 'kv-static', 'train-static', 'both-static', 'prio-static')),
    ('借用间隔', ('base-fit', 'both-fit', 'prio-fit', 'both-fit-rack', 'both-idle')),
    ('自由共享', ('base-pin', 'both-pin', 'prio-pin')),
)


def render(summary):
    rows = {r['policy']: r for r in summary if r['stage'] == 'holdout' and
            int(r['jobs']) == 2 and int(r['rate']) == 55}
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="665" '
         'viewBox="0 0 1120 665" role="img" aria-labelledby="title desc">',
         '<title id="title">隔离与共享的代价</title>',
         '<desc id="desc">双训练作业下各方案的训练时间相对独占增幅与 KV 的 P95 时延。</desc>',
         '<rect width="1120" height="665" fill="white"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#192d42">']

    def text(x, y, label, size=15, color='#192d42', weight=400, anchor='start'):
        s.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                 f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, color, thickness=1):
        s.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
                 f'stroke="{color}" stroke-width="{thickness}" fill="none"/>')

    text(28, 38, '只预留训练数据路径，仍可能拖慢训练', 24, weight=700)
    text(28, 67, '留出实验 · 双训练作业 · 名义 KV 负载 55% · 每项 6 个配对种子', 16)
    text(112, 108, '策略', 17, weight=700)
    text(308, 108, '最慢训练时间相对独占的变化', 17, weight=700)
    text(766, 108, 'KV P95（ms）', 17, weight=700)
    values = [rows[p] for _, group in GROUPS for p in group]
    max_pct = max(float(r['high_pct']) for r in values)
    max_ms = max(float(r['kv_p95_us']) / 1000 for r in values)
    span = max(80, 20 * (1 + int(max_pct // 20)))
    scale_ms = max(5, int(max_ms) + 1)
    x = lambda v: 325 + 330 * v / span
    w = lambda v: 760 + 252 * v / scale_ms
    for v in range(0, span + 1, 20):
        line(x(v), 141, x(v), 598, '#dce6f0')
        text(x(v), 135, f'{v}%', 13, '#536882', anchor='middle')
    for v in range(scale_ms + 1):
        line(w(v), 141, w(v), 598, '#dce6f0')
        text(w(v), 135, str(v), 13, '#536882', anchor='middle')
    line(x(5), 141, x(5), 598, '#489675', 1.8)
    y = 164
    for label, group in GROUPS:
        text(24, y+5, label, 15, '#425c77', 600)
        for p in group:
            point, lo, hi = (float(rows[p][k]) for k in ('train_over_iso_pct', 'low_pct', 'high_pct'))
            ms = float(rows[p]['kv_p95_us']) / 1000
            color = '#15715a' if point <= 5 else '#b24628'
            text(112, y+5, p, 15, weight=600 if p == 'both-fit' else 400)
            line(x(lo), y, x(hi), y, color, 3)
            s.append(f'<circle cx="{x(point):.2f}" cy="{y}" r="5" fill="{color}"/>')
            text(725, y+5, f'{point:+.2f}%', 14, color, anchor='end')
            line(w(0), y, w(ms), y, '#4875a7', 10)
            text(1085, y+5, f'{ms:.3f}', 14, '#284f76', anchor='end')
            y += 33
        line(24, y-15, 1090, y-15, '#dce6f0')
        y += 9
    text(26, 639, '左图横线为配对自助法 95% 区间，绿色竖线为 5% 研究阈值。两项指标均越小越好。', 15)
    return '\n'.join([*s, '</g>', '</svg>', ''])


def run(check=False, root=OUT):
    with (root / 'summary.csv').open() as f:
        figure = render(csv.DictReader(f))
    target = root / 'isolation.svg'
    if check:
        if target.read_text() != figure:
            raise ValueError('figure differs from recomputed data')
    else:
        target.write_text(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    run(parser.parse_args().check)
