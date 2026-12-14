"""Render holdout gain with matched layout intervals. Requires no font or plotting library."""
from math import ceil, floor

def draw(rows):
    data = {(r['scene'],r['base'],r['new']):r for r in rows if r['metric']=='span_us'}
    groups = [('sparse','4 / 32',25),('half','16 / 32',25),('threequarters','24 / 32',25),
              ('full','32 / 32',25),('mildfull','32 / 32',50)]
    cols = [('original','placed','统一布局相对原序','#185E9D'),
            ('placed','guarded','分片换位相对统一布局','#047960')]
    all_data = [data[g,a,b] for g,_,_ in groups for a,b,_,_ in cols]
    left = min(-5,5*floor(min(d['low'] for d in all_data)/5))
    right = max(10,5*ceil(max(d['high'] for d in all_data)/5))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="424" viewBox="0 0 1080 424">',
           '<title>独立布局上各阶段的增量收益</title>',
           '<rect width="1080" height="424" fill="white"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#172F42">']
    def text(x,y,value,size=16,anchor='start',weight=400,color='#172F42'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{value}</text>')
    text(26,38,'同一双叶标定规则下，布局与分片换位各节省多少时间',23,weight=700)
    text(26,68,'128 端点，4 MiB。点为整轮耗时降幅，横线为 8 个布局配对重采样的 95% 区间。',16)
    text(26,112,'慢架数',17,weight=700)
    text(119,112,'慢上联',17,weight=700)
    for index,(_,count,rate) in enumerate(groups):
        y = 150+index*45
        text(29,y+5,count)
        text(118,y+5,f'{rate} Gbit/s',15)
        svg.append(f'<path d="M22,{y+22}H1062" stroke="#e8eff4"/>')
    for n,(a,b,name,color) in enumerate(cols):
        x = 238+416*n
        text(x,112,name,18,weight=700,color=color)
        def at(v):
            return round(x+(v-left)*300/(right-left),2)
        for v in range(left,right+1,5):
            xp = at(v)
            c = '#8b9eab' if v==0 else '#dbe4eb'
            svg.append(f'<path d="M{xp},126V352" stroke="{c}"/>')
            text(xp,374,str(v)+'%',14,'middle',color='#4f6675')
        for i,(g,_,_) in enumerate(groups):
            y = 150+i*45
            d = data[g,a,b]
            lo,hi,pt = (at(d[k]) for k in ('low','high','reduction'))
            svg.append(f'<path d="M{lo},{y}H{hi}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{pt}" cy="{y}" r="5" fill="{color}"/>')
            text(x+389,y+5,format(d['reduction'],'.2f')+'%',16,'end',600,color)
    text(26,405,'右侧为改善。两步使用不同的分母，百分比需按比例合并。慢上联位置在每次集合通信内固定。',15)
    return '\n'.join(svg+['</g>','</svg>',''])
