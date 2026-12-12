"""Standalone vector charts for the printable report. Pure display transformations."""
from math import ceil,log10,floor,isfinite
from xml.sax.saxutils import escape
import numpy as np

INK='#103147'
MUTED='#486577'
LINE='#d3e0e5'
TEAL='#00766b'
NAVY='#265477'
ORANGE='#be552a'
BLUE='#427ea9'
WHITE='#ffffff'
PALETTE=[TEAL,NAVY,ORANGE,'#856398','#a57918']


class Svg:
    def __init__(self,height,title):
        self.height=height
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" '
                    f'width="1000" height="{height}" role="img"><title>{escape(title)}</title>']
        self.box(0,0,1000,height,WHITE,0)
    def box(self,x,y,w,h,c=LINE,r=6):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def line(self,x1,y1,x2,y2,c=LINE,width=1.5,dashed=False):
        dash=' stroke-dasharray="7 6"' if dashed else ''
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                          f'stroke="{c}" stroke-width="{width}" stroke-linecap="round"{dash}/>')
    def dot(self,x,y,c,r=6):
        self.parts.append(f'<circle cx="{x}" cy="{y}" fill="{c}" r="{r}" stroke="white" stroke-width="2"/>')
    def label(self,x,y,t,c=INK,size=22,align='start',bold=False):
        w=700 if bold else 400
        self.parts.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" '
                          f'text-anchor="{align}" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">'
                          +escape(str(t))+'</text>')
    def end(self):
        return ''.join(self.parts)+'</svg>'


def network():
    g=Svg(317,'同脊在不同叶对之间的复用与上联冲突')
    for j in range(2):
        dx=500*j
        g.box(dx+5,3,490,310,'#f1f6f8',14)
        g.label(dx+26,44,['同一脊可以复用','跨叶对共用上联'][j],INK,25,bold=True)
        nodes=[(dx+85,121),(dx+85,215),(dx+250,168),(dx+415,121),(dx+415,215)]
        for i in [0,1,3,4]:
            g.line(*nodes[i],*nodes[2],c='#ccdbe0',width=4,dashed=True)
        for i,c in [(0,TEAL),(3,TEAL),(4,BLUE)]:
            g.line(*nodes[i],*nodes[2],c=c,width=6)
        if not j:g.line(*nodes[1],*nodes[2],c=BLUE,width=6)
        else:
            g.line(*nodes[0],*nodes[2],c=ORANGE,width=11)
            g.label(dx+179,115,'冲突',ORANGE,19,'middle',True)
        for i,((x,y),name) in enumerate(zip(nodes,['源叶 1','源叶 2','脊 k','目的叶 1','目的叶 2'])):
            color=INK if i==2 else (MUTED if (i==1 and j) else NAVY)
            g.box(x-53,y-23,106,46,color)
            g.label(x,y+7,name,WHITE,20,'middle',True)
        g.label(dx+250,281,['不同源叶和目的叶，各用独立链路','源叶 1 发往两处，争用同一个出口'][j],
                MUTED,20,'middle')
    return g.end()


def ticks(low,high,steps=5):
    if not isfinite(low+high) or high<low:raise ValueError('bad range')
    if high==low:high+=1
    approx=(high-low)/steps
    p=10**floor(log10(approx))
    d=next(k*p for k in [1,1.5,2,2.5,3,4,5,6,7.5,8,10] if k*p>=approx)
    return [round(i*d,8) for i in range(floor(low/d),ceil(high/d)+1)]


def curves(xs,lines,xlabel,ylabel,*,pct=False,categorical=False,height=412):
    if len(xs)<2 or any(len(y)!=len(xs) for _,y in lines) or not 1<=len(lines)<=5:
        raise ValueError('empty or inconsistent series')
    g=Svg(height,ylabel+' 与 '+xlabel)
    xx=np.arange(len(xs)) if categorical else np.array(xs,float)
    if not (np.diff(xx)>0).all():raise ValueError('x must increase')
    all_y=np.asarray([y for _,y in lines],float)
    if not np.all(np.isfinite(all_y)):raise ValueError('nonfinite series')
    ytick=ticks(min(0,all_y.min()),max(0,all_y.max()),5)
    left,right,top,bottom=91,961,76,height-77
    x=lambda v:float(left+(right-left)*(v-xx[0])/(xx[-1]-xx[0]))
    y=lambda v:float(bottom-(bottom-top)*(v-ytick[0])/(ytick[-1]-ytick[0]))
    g.label(12,31,ylabel,INK,21,bold=True)
    for j,(key,_) in enumerate(lines):
        xk=321+j*(670/len(lines))
        g.line(xk,24,xk+23,24,PALETTE[j],4)
        g.dot(xk+12,24,PALETTE[j],6)
        g.label(xk+33,31,key,MUTED,19)
    for t in ytick:
        g.line(left,y(t),right,y(t),MUTED if t==0 else LINE,1.6)
        g.label(left-14,y(t)+7,f'{t:g}'+('%' if pct else ''),MUTED,18,'end')
    for a,t in zip(xx,xs):
        g.label(x(a),bottom+29,str(t),MUTED,18,'middle')
    for j,(_,sy) in enumerate(lines):
        coords=[(x(v),y(float(w))) for v,w in zip(xx,sy)]
        for a,b in zip(coords,coords[1:]):g.line(*a,*b,c=PALETTE[j],width=3.8)
        for a,b in coords:g.dot(a,b,PALETTE[j],6.7)
    g.label(525,height-8,xlabel,MUTED,19,'middle')
    return g.end()


def intervals(rows):
    if not rows or any(a>b or not isfinite(a+b+p) for _,p,a,b in rows):
        raise ValueError('inverted or missing interval')
    g=Svg(103+len(rows)*52,'相对下降及成对重采样区间')
    left,right=311,865
    ts=ticks(min(0,min(a for _,_,a,b in rows)),max(0,max(b for _,_,a,b in rows)),5)
    x=lambda v:left+(right-left)*(v-ts[0])/(ts[-1]-ts[0])
    g.label(10,29,'对照方法',MUTED,19)
    g.label(587,29,'相对下降与 95% 区间',MUTED,19,'middle')
    g.label(985,29,'点估计',MUTED,19,'end')
    for t in ts:
        g.line(x(t),50,x(t),g.height-36,MUTED if t==0 else LINE,2 if t==0 else 1.3)
        g.label(x(t),g.height-9,f'{t:g}%',MUTED,18,'middle')
    for i,(name,p,lo,hi) in enumerate(rows):
        y=74+52*i
        c=TEAL if lo>0 else (ORANGE if hi<0 else NAVY)
        g.label(10,y+7,name,INK,21)
        g.line(x(lo),y,x(hi),y,c,5)
        for a in (lo,hi):g.line(x(a),y-7,x(a),y+7,c,3)
        g.dot(x(p),y,c,8.5)
        g.label(985,y+7,f'{p:+.1f}%'.replace('-','−'),c,22,'end',True)
    return g.end()


def heatmap(ecmp,ark,duration):
    a,b=map(lambda q:np.asarray(q,dtype=float),(ecmp,ark))
    if (a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=4 or not a.shape[1] or duration<=0
        or not np.isfinite([a,b]).all() or min(a.min(),b.min())<0):
        raise ValueError('expected nonnegative active counts on four spines')
    limit=max(1,ceil(max(a.max(),b.max())))
    g=Svg(405,'25 QPS 下各脊路径的平均在途流数')
    def color(v):
        cool=np.array([237,245,246.])
        mid=np.array([19,143,132.])
        deep=np.array([15,45,74.])
        x=v/limit*2
        c=cool*(1-x)+x*mid if x<1 else mid*(2-x)+(x-1)*deep
        return '#%02x%02x%02x'%tuple(int(round(t)) for t in c)
    g.label(4,28,'每条脊路径的平均在途流数',INK,22,bold=True)
    for j in range(100):g.box(590+3*j,9,3.1,17,color(limit*j/99),0)
    g.label(577,26,'0',MUTED,18,'end')
    g.label(906,26,str(limit),MUTED,18)
    left=139
    width=826/a.shape[1]
    for n,(name,matrix) in enumerate([('ECMP',a),('ARK',b)]):
        base=48+154*n
        g.label(6,base+70,name,NAVY,20,bold=True)
        for k,band in enumerate(matrix):
            g.label(left-12,base+32*k+22,'脊 '+str(k+1),MUTED,17,'end')
            for j,v in enumerate(band):g.box(left+j*width,base+k*32,width+.19,30,color(v),0)
    for j in range(6):
        x=left+826*j/5
        g.line(x,337,x,344,MUTED)
        g.label(x,367,f'{j*duration/5:.1f}',MUTED,18,'middle')
    g.label(553,397,'自首条请求到达后的仿真时间（秒）',MUTED,19,'middle')
    return g.end()
