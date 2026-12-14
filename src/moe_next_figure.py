"""Plot the mixed-case communication / busiest-device tradeoff from the raw table."""
import argparse
from statistics import mean
from .moe_next import POLICIES, OUT, CASES
from .moe_next_audit import check,load,compare,encode


def points(rows):
    raw = {}
    for policy in POLICIES:
        r = [x for x in rows if x['case']=='mixed' and x['policy']==policy]
        check(len({x['seed'] for x in r})==len(r)==8,'incomplete mixed case')
        raw[policy] = tuple(mean(float(x[key]) for x in r) for key in ('peak_tasks','cct_us'))
    base_x,base_y = raw['hot-cpu']
    return {k:(100*(x/base_x-1),100*(1-y/base_y)) for k,(x,y) in raw.items()}


def plot(rows):
    X = lambda v: 118+19.5*v
    Y = lambda v: 365-13*v
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 476" width="820" height="476">',
           '<title>Relative changes versus hot-cpu, mixed case, 8 paired layouts</title>',
           '<rect width="820" height="476" fill="white"/>',
           '<g font-family="sans-serif" fill="#133047" font-size="14">',
           '<text x="32" y="34" font-size="20" font-weight="bold">MoE dispatch · fixed budget of 8 replicas</text>',
           '<text x="32" y="60">Means of 8 seeds relative to hot-cpu. Lower peak load and faster dispatch are preferred.</text>',
           '<rect x="79" y="79" width="136.5" height="247" fill="#ddf5ee"/>']
    for k in range(0,31,5):
        svg.extend([f'<path d="M{X(k)} 79 V417" stroke="#cedbe3"/>',
                    f'<text x="{X(k)}" y="438" text-anchor="middle">{k}%</text>'])
    for k in range(0,21,5):
        svg.extend([f'<path d="M79 {Y(k)} H742" stroke="#cedbe3"/>',
                    f'<text x="69" y="{Y(k)+5}" text-anchor="end">{k}%</text>'])
    svg.extend(['<text transform="translate(20,251) rotate(-90)" text-anchor="middle">Reduction in dispatch time</text>',
                '<text x="410" y="464" text-anchor="middle">Increase in peak tasks per physical endpoint</text>',
                '<path d="M215.5 79 V417 M79 326 H742" stroke="#16856a" stroke-width="1.6" stroke-dasharray="5 4"/>',
                '<text x="226" y="101" fill="#156754">5% peak cap</text>',
                '<text x="280" y="319" fill="#156754">3% improvement</text>',
                '<text x="146" y="171" fill="#156754" text-anchor="middle">Target region</text>'])
    positions = {'none':(716,404),'hot-even':(514,340),'hot-cpu':(157,385),
                 'hot-net':(155,304),'leaf-cpu':(554,233),
                 'leaf-net':(713,158),'leaf-even':(540,105)}
    for name,(x,y) in points(rows).items():
        u,v = positions[name]
        color = '#ad4612' if name.startswith('leaf') else '#214c91'
        svg.extend([f'<path d="M{X(x):.2f} {Y(y):.2f} L{u} {v-5}" stroke="{color}"/>',
                    f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="4.5" fill="{color}"><title>{name} ({x:.2f}%, {y:.2f}%)</title></circle>',
                    f'<rect x="{u-40}" y="{v-14}" width="80" height="19" fill="#ffffff"/>',
                    f'<text x="{u}" y="{v}" text-anchor="middle" fill="{color}" font-weight="bold">{name}</text>'])
    return '\n'.join([*svg,'</g></svg>'])+'\n'


def diagnostic(rows):
    out = []
    for case in (*CASES,'budget'):
        subset = [r for r in rows if r['case']==case]
        dest = [r for r in subset if r['policy']=='hot-net']
        for base in ('hot-cpu','hot-even'):
            ref = [r for r in subset if r['policy']==base]
            check([r['pair_sha'] for r in ref]==[r['pair_sha'] for r in dest],
                  'different placement')
            out.append(compare(case,base,'hot-net',ref,dest))
    return encode(out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    rows = load('runs.csv')+load('budget.csv')
    write = p.parse_args().write
    for name,material in (('tradeoff.svg',plot(rows)),('shared_identity.csv',diagnostic(rows))):
        if write:
            (OUT/name).write_text(material)
        else:
            check((OUT/name).read_text()==material,'stale '+name)
