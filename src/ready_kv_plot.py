"""Two aligned interval panels for complete-policy and externality effects."""
import argparse
import csv
from math import floor,ceil,log10
from .ready_kv import OUT
from .recheck import require

COLUMNS = [('conversation','对话请求'),('toolagent','工具请求')]
GROUPS = [('base','32 块 · 即时'),('large','128 块 · 即时'),('lag','释放延迟 200 μs'),
          ('s4','串行 4 μs'),('cost','串行 3/4/5 μs')]
BLUE = '#145189'
TEAL = '#00735E'


def ticks(values):
    lo,hi = min(0,min(values)),max(0,max(values))
    raw = (hi-lo)/4
    unit = 10**floor(log10(raw))
    step = next(x*unit for x in [1,2,2.5,5,10] if x*unit>=raw)
    return [j*step for j in range(floor(lo/step),ceil(hi/step)+1)]


def plot():
    with (OUT/'effects.csv').open() as fp:
        items = {(r['scene'],r['shape'],r['base']):tuple(map(float,[r['reduction'],r['low'],r['high']]))
                 for r in csv.DictReader(fp) if r['metric']=='mean_us' and r['new']=='free'}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="565" viewBox="0 0 1100 565">',
           '<title>网络传输均值降幅与配对重采样区间</title>',
           '<rect width="1100" height="565" fill="#ffffff"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="#142f45" font-size="16">']
    def text(x,y,value,extra=''):
        svg.append(f'<text x="{x:.2f}" y="{y}" {extra}>{value}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        svg.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>')
    text(28,36,'256 端点在线调度 · 完整算法的平均耗时降幅（%）','font-size="23" font-weight="bold"')
    for title,x,color in [('相对分步调度',30,BLUE),('相对联合仅看自身',226,TEAL)]:
        line(x,67,x+32,67,color,3)
        text(x+40,73,title,f'fill="{color}"')
    text(465,73,'向右表示改善 · 各点为 6 对窗口的均值之比，线段为 95% 描述性区间','font-size="15"')
    for i,(g,label) in enumerate(GROUPS):
        y = 155+i*72
        text(28,y+6,label)
        line(25,y+33,1070,y+33,'#e4ebef')
    for j,(shape,title) in enumerate(COLUMNS):
        x0 = 191+j*451
        text(x0,109,title,'font-size="19" font-weight="bold"')
        for i,(g,label) in enumerate(GROUPS):
            separate = i==4
            values = [v for (a,s,b),vs in items.items() if (a=='cost')==separate
                      and b in ('split','own') for v in vs]
            axis = ticks(values)
            pos = lambda a:x0+(a-axis[0])/(axis[-1]-axis[0])*320
            y = 155+i*72
            for tick in axis:
                line(pos(tick),y-31,pos(tick),y+31,'#738694' if tick==0 else '#e5edf2',1.5 if tick==0 else 1)
                if i in (3,4):
                    text(pos(tick),y+47 if i==4 else y+31,f'{tick:g}',
                         'font-size="12" fill="#536575" text-anchor="middle"')
            for k,(baseline,color) in enumerate([('split',BLUE),('own',TEAL)]):
                avg,lo,hi = items[g,shape,baseline]
                h = y-13+22*k
                line(pos(lo),h,pos(hi),h,color,3)
                for edge in (lo,hi):
                    line(pos(edge),h-5,pos(edge),h+5,color,2)
                svg.append(f'<circle cx="{pos(avg):.2f}" cy="{h}" r="5" fill="{color}"/>')
                text(x0+410,h+5,f'{avg:.2f}%',f'fill="{color}" text-anchor="end"')
    text(28,540,'最后一行使用单独的刻度。串行 3/4/5 μs 依次对应分步、联合仅看自身和完整算法。其余未注明容量者均为 32 块。',
         'font-size="15" fill="#485f70"')
    return '\n'.join(svg+['</g>','</svg>',''])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    target = OUT/'intervals.svg'
    svg = plot()
    if p.parse_args().write:
        target.write_text(svg)
    require(svg==target.read_text(),'interval plot changed')
