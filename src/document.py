"""Shared book design for portable Markdown and print-ready Chinese PDF."""
from __future__ import annotations
import html
import re
from pathlib import Path
from .lab import ROOT

PUBLIC='https://github.com/keqing111/simai-grad/blob/research/simai-lab/'


class Book:
    def __init__(self,base=ROOT/'reports',footer='分离式推理的跨机架 KV 迁移'):
        self.base=Path(base).resolve()
        self.footer=footer
        self.pages=[]
        self.plots=set()

    def page(self,kicker,title,body,kind=''):
        if not body.strip() or any(title==row[1] for row in self.pages):raise ValueError(title)
        self.pages.append((kicker,title,body.strip(),kind))

    def figure(self,name,svg,caption):
        if name in self.plots or not re.fullmatch(r'[a-z0-9_-]+',name):raise ValueError(name)
        self.plots.add(name)
        p=self.base/'figures'/f'{name}.svg'
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text(svg+'\n')
        return f'![{caption}](figures/{name}.svg)\n\n*{caption}*'

    def compose(self):
        from markdown import markdown
        document=[]
        parts=[]
        for no,(kicker,title,body,kind) in enumerate(self.pages,1):
            heading=f'## {no:02d}　{title}' if kind!='cover' else f'# {title}'
            document.append(f'{heading}\n\n*{kicker}*\n\n{body}')
            content=markdown(body,extensions=['tables','fenced_code','sane_lists'])
            content=content.replace('href="../','href="'+PUBLIC)
            content=content.replace('<p><em>','<p class="caption"><em>')
            content=content.replace('<p><img','<p class="graphic"><img')
            section=f'<section class="{kind}" id="p{no}"><div class="kicker">{html.escape(kicker)}</div>'
            title_html=html.escape(title)
            if kind=='cover':title_html=title_html.replace('跨机架 KV','跨机架<br>KV')
            parts.append(section+f'<h1>{title_html}</h1>'+content+'</section>')
        first='' if self.pages and self.pages[0][-1]=='cover' else '# 面向分离式推理的跨机架 KV 缓存传输调度\n\n'
        md=first+'\n\n---\n\n'.join(document)+'\n'
        css=(ROOT/'tools/report.css').read_text().replace('__FONT__',(ROOT/'build/font').as_uri())
        css=css.replace('分离式推理的跨机架 KV 迁移',self.footer)
        title=self.pages[0][1] if not first else '面向分离式推理的跨机架 KV 缓存传输调度'
        page='<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        page+='<title>'+html.escape(title)+'</title><style>'+css+'</style></head>'
        return md,page+'<body>'+''.join(parts)+'</body></html>'

    def save(self,name='report',pdf=False,strict=True):
        md,doc=self.compose()
        self.base.mkdir(exist_ok=True,parents=True)
        (self.base/f'{name}.md').write_text(md)
        if not pdf:return
        from weasyprint import HTML
        for weight in ('Regular','Bold'):
            if not (ROOT/'build/font'/f'NotoSansCJKsc-{weight}.otf').exists():
                raise FileNotFoundError('Run python3 tools/fonts.py before generating the PDF')
        pages=HTML(string=doc,base_url=self.base.as_uri()+'/').render()
        markers=[next((a for a in p.anchors if a.startswith('p') and a[1:].isdigit()),'-')
                 for p in pages.pages]
        print('page starts',markers,flush=True)
        if strict and (len(pages.pages)!=len(self.pages) or '-' in markers):
            raise ValueError('page overflow, inspect PDF preview')
        pages.write_pdf(self.base/f'{name}.pdf')
