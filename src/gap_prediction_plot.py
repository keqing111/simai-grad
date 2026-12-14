"""Training overhead versus whole-request KV P95 from the paired SimAI results."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from .gap_prediction import ROOT, OUT

INK = '#182e46'
BLUE = '#195b9e'
TEAL = '#00755a'
RED = '#b54c2c'


def render():
    font = ROOT/'build/font'
    reg = FontProperties(fname=str(font/'NotoSansCJKsc-Regular.otf'))
    bold = FontProperties(fname=str(font/'NotoSansCJKsc-Bold.otf'))
    with (OUT/'summary.csv').open() as fp:
        data = {(r['scene'],r['method']):r for r in csv.DictReader(fp)}
    fig,axes = plt.subplots(1,2,figsize=(12.4,5.4))
    fig.subplots_adjust(left=.08,right=.975,top=.73,bottom=.22,wspace=.14)
    fig.text(.04,.91,'可借用的时间相同，出现顺序会改变调度结果',fontproperties=bold,color=INK,fontsize=19)
    fig.text(.04,.84,'横轴为最慢训练作业相对独占的耗时增幅，纵轴为 KV P95 相对整请求按时长借用的降幅。越靠左上越好。',
             fontproperties=reg,color='#435b71',fontsize=11)
    labels = [('exact','已知空档',BLUE),('history','历史下限',TEAL),('nominal','固定预估',TEAL),
              ('clock','裸传输时间',RED),('idle','有空就借',RED)]
    for ax,(key,label) in zip(axes,[('jitter','随机长短交替'),('phase','长短成段出现')]):
        points = {m:r for (s,m),r in data.items() if s==key}
        ax.set_xlim(-.35,11)
        ax.set_ylim(-1,44)
        ax.fill_between([-.35,5],5,44,color='#e6f4ef',zorder=0)
        ax.axvline(5,ls='--',color='#5a756f',lw=1)
        ax.axhline(5,ls='--',color='#5a756f',lw=1)
        ax.set_yticks([0,5,10,20,30,40])
        ax.set_xticks([0,2,4,5,6,8,10])
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#c3d0db',alpha=.53,lw=.7)
        ax.set_title(label,fontproperties=bold,loc='left',fontsize=13,color=INK,pad=8)
        ax.tick_params(axis='both',labelsize=9,colors='#536c81',length=0,pad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for m,name,c in labels:
            x = 100*(float(points[m]['train_us'])/float(points['iso']['train_us'])-1)
            y = 100*(1-float(points[m]['p95_us'])/float(points['whole']['p95_us']))
            ax.scatter(x,y,s=63,color=c,edgecolors='white',zorder=3)
            off = (-8,5) if m=='idle' else (-7,-14) if m=='nominal' else (8,3)
            ax.annotate(name,(x,y),xytext=off,textcoords='offset points',
                        ha='right' if off[0]<0 else 'left',fontproperties=bold,fontsize=10,color=c)
        ax.set_xlabel('训练耗时增幅（%）',fontproperties=reg,fontsize=10,color=INK)
    axes[0].set_ylabel('KV P95 降幅（%）',fontproperties=reg,fontsize=10,color=INK)
    fig.text(.04,.045,'64 端点 · 每组 8 个配对种子 · 512 KiB 串行分片。浅绿色仅标示两项均值门槛，未包含逐种子与其他副作用判据。',
             fontproperties=reg,fontsize=10,color='#435b71')
    fig.savefig(OUT/'tradeoff.png',dpi=144,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    render()
