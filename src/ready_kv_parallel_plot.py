"""Write/check a standalone stacked chart of the measured control and network time."""
import argparse
from .ready_kv_parallel_audit import load_csv,require,OUT


def plot():
    rows = {(int(r['p']),r['method']):r for r in load_csv(OUT/'means.csv') if r['shape']=='toolagent'}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="958" height="548" viewBox="0 0 958 548">',
           '<title>工具轨迹上的控制发起等待与发包后耗时</title>',
           '<rect width="958" height="548" fill="#fff"/>',
           '<g fill="#172e47" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="15">']
    def text(x,y,v,props=''):
        svg.append(f'<text x="{x:.2f}" y="{y}" {props}>{v}</text>')
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')
    text(28,35,'增加服务台能减轻排队，额外评分仍有代价','font-size="23" font-weight="bold"')
    blue,gold = '#205477','#ecac49'
    for x,c,v in [(28,gold,'服务及排队'),(179,blue,'发包后至网络完成')]:
        rect(x,52,19,14,c)
        text(x+27,65,v)
    text(424,65,'工具轨迹 · 每组 6 个配对窗口 · 平均时间（μs）','fill="#4b6273"')
    x0,scale = 207,1.9
    for v in range(0,351,50):
        rect(x0+v*scale,100,1,370,'#d7e2ec')
        text(x0+v*scale,92,v,'text-anchor="middle" font-size="13"')
    for i,p in enumerate((1,2,8)):
        y = 115+130*i
        text(27,y+41,f'{p} 台','font-weight="bold" font-size="17"')
        for j,(m,title) in enumerate((('split','分步'),('own','仅看自身'),('free','完整'))):
            row = rows[p,m]
            h = y+j*34
            wait,post,avg = [float(row[k]) for k in ('wait_us','post_us','mean_us')]
            text(98,h+15,title)
            rect(x0,h,wait*scale,21,gold)
            rect(x0+wait*scale,h,post*scale,21,blue)
            text(x0+avg*scale+7,h+16,f'{avg:.2f}','font-weight="bold"')
        if i<2:
            rect(25,y+109,894,1,'#d7e2ec')
    text(28,517,'同组内服务台数相同。分步、仅看自身、完整算法的每请求固定服务时间依次为 3、4、5 μs。','fill="#42586c"')
    return '\n'.join(svg+['</g>','</svg>',''])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    target = OUT/'queue.svg'
    result = plot()
    if p.parse_args().write:
        target.write_text(result)
    require(result==target.read_text(),'queue figure changed')
