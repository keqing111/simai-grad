"""Deterministic SVG from the MoE study tables. Uses no raw logs or plotting runtime."""
import argparse
from math import ceil
from .ready_moe_audit import read,check,OUT,CASES


def plot(effects,means):
    names = {'mixed':'Stable','uniform':'Uniform','partial':'Partial shift',
             'transition':'Transition','shift':'Full shift'}
    rows = [r for r in effects if (r['mode'],r['base'],r['new'],r['metric'])==
            ('fair','cpu','probe','total_us')]
    check([(int(r['n']),r['scene']) for r in rows]==list(CASES),'missing estimates')
    extent = max(10,5*ceil(max(abs(float(x[k])) for x in rows for k in ('low','high'))/5))
    x = lambda v:350+180*v/extent
    ink,sub,blue,green,grid = '#16354a','#455d71','#1a5d94','#087861','#d6dfe6'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 460" width="1040" height="460">',
           '<title>Probe vs CPU communication costs by load, including count synchronization</title>',
           '<rect width="1040" height="460" fill="#ffffff"/>',
           f'<g font-family="DejaVu Sans,sans-serif" font-size="14" fill="{ink}">']

    def label(u,v,text,colour=ink,style=''):
        svg.append(f'<text x="{u}" y="{v}" fill="{colour}" {style}>{text}</text>')

    def line(a,b,c,d,colour=grid,width=1):
        svg.append(f'<path d="M{a:.2f} {b} L{c:.2f} {d}" stroke="{colour}" stroke-width="{width}"/>')

    bold = 'font-weight="bold"'
    center = 'text-anchor="middle"'
    right = 'text-anchor="end"'
    label(28,33,'A    Change in total communication time',ink,bold+' font-size="19"')
    label(28,58,'Probe vs CPU. Positive values mean faster completion.',sub)
    label(647,33,'B    Control cost',ink,bold+' font-size="19"')
    label(647,58,'Mean AllGather time (µs)',sub)
    line(620,21,620,406)
    label(28,88,'128 endpoints',blue,bold)
    label(28,279,'256 endpoints',green,bold)
    for tick in range(-extent,extent+1,5):
        u = x(tick)
        line(u,101,u,367,grid if tick else sub,1 if tick else 1.5)
        label(f'{u:.2f}',390,f'{tick}%',sub,center)
    for j,r in enumerate(rows):
        c = blue if j<5 else green
        y = 114+31*j+(30 if j>=5 else 0)
        label(28,y+5,names[r['scene']])
        low,mid,high = [float(r[k]) for k in ('low','reduction','high')]
        line(x(low),y,x(high),y,c,2)
        for val in (low,high):
            line(x(val),y-4,x(val),y+4,c,1.4)
        svg.append(f'<circle cx="{x(mid):.2f}" cy="{y}" r="5" fill="{c}"/>')
        label(598,y+5,f'{mid:.2f}%',c,right)
    for j,n in enumerate((128,256)):
        c = blue if j==0 else green
        top = 88+154*j
        label(647,top,f'{n} endpoints',c,bold)
        for k,m in enumerate(('full','probe','thin')):
            r = next(r for r in means if int(r['n'])==n and r['method']==m and r['case']=='mixed')
            y = top+31+34*k
            label(647,y+5,('Full','Probe','CPU / Thin')[k])
            v = float(r['control_us'])
            size = 12.1*v
            color = c if k==1 else '#aec3d2'
            svg.append(f'<rect x="742" y="{y-8}" width="{size:.2f}" height="16" fill="{color}"/>')
            label(1011,y+5,f'{v:.2f}',ink,right)
    line(28,407,1012,407)
    label(28,436,'8 paired seeds per row. Whiskers show 95% paired bootstrap intervals. Total includes counts, dispatch and return.',sub)
    return '\n'.join([*svg,'</g></svg>'])+'\n'


def main(write=False):
    text = plot(read('effects.csv'),read('means.csv'))
    target = OUT/'control.svg'
    if write:
        target.write_text(text)
    check(target.read_text()==text,'changed SVG')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    main(**vars(p.parse_args()))
