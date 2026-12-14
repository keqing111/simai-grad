"""Create editable Word source chapters with Office equations and embedded plots."""
import argparse
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import urljoin
from docx import Document
from docx.shared import Pt,Mm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/'build/formats'
DOCS = ROOT/'docs'
OUT = ROOT/'reports/manuscripts'
URL = 'https://github.com/keqing111/simai-grad/'
EDITIONS = {
    'kv':('KV 缓存传输',2,'ready_kv_parallel'),
    'ar':('AllReduce 通信',1,None),
    'moe':('MoE 专家分流',3,'expert_trace')
}
LEADS = {
    'ar':'已知容量表下，伙伴重排和分片换位在不同密度上有独立的正面结果。换位判据约束每轮的最大端口净荷串行化时间，不能保证包级执行更快。本文保留中间密度退化和强对照差距。',
    'kv':'在 256 个网络端点上，先把选端和选路合并，再估计给已有传输造成的等待。计入控制排队前两步都有增量。控制器变慢时，额外等待可以超过全部网络收益。',
    'moe':'在给定副本和专家选择的条件下，有限的计数信息可以约束计算峰值并改变跨架收量。控制同步节省与业务收益分别测量。公开专家选择记录用于检查合成负载上的结论能否外推。'
}


def section(name,index):
    text = (DOCS/name).read_text()
    parts = re.split(r'(?m)^## ',text)[1:]
    return '## '+parts[index-1].strip()+'\n'


def links(m):
    alt,href = m.groups()
    if href.startswith(('http','#')):
        return m.group()
    file = (DOCS/href.split('#')[0]).resolve()
    path = file.relative_to(ROOT).as_posix()
    if not file.exists():
        raise ValueError('missing '+path)
    return '['+alt+']('+URL+('tree/' if file.is_dir() else 'blob/')+'research/simai-lab/'+path+')'


def source(key):
    label,idx,extra = EDITIONS[key]
    text = (DOCS/f'ready_{key}.md').read_text()
    title,body = text.strip().split('\n',1)
    rel = section('ready_related.md',{'kv':1,'ar':2,'moe':3}[key])
    proof = section('proofs.md',idx)
    if key=='kv':
        proof = '## 在途代价的反事实检验\n\n'+proof.split('### 直接测量给旧流增加的等待')[1]
    else:
        proof = re.sub(r'^## \d+　','## ',proof)
    text = title+'\n\n**研究结论**　'+LEADS[key]+'\n\n'
    text += '## 相关工作与本文定位\n\n'+rel.split('\n',1)[1].strip()+'\n\n'+body.strip()
    text += '\n\n## 附录 A　'+proof[3:]
    if extra:
        text += '\n\n## 附录 B　'+(DOCS/f'{extra}.md').read_text().strip()[2:]
    text += '\n\n## 资料与研究范围\n\n'
    text += '本稿为研究章节素材，仿真测量限于网络阶段。数据、推导和图表由人工智能辅助整理。正文内链接指向原始研究或本项目的复核文件。文献的核对范围见[相关工作记录](ready_related.md)。\n'
    text = re.sub(r'(?<!!)\[([^\]\n]+)\]\(([^)\n]+)\)',links,text)
    charts = []
    def chart(m):
        image = (DOCS/m[2]).resolve()
        if not image.exists():
            raise ValueError('missing chart '+str(image))
        charts.append(image)
        return '!['+m[1]+']('+image.name+'.png){width=6.35in}'
    text = re.sub(r'!\[([^\]\n]+)\]\(([^)\n]+\.svg)\)',chart,text)
    return text,charts


def rgb(code):
    return RGBColor.from_string(code)


def char_style(style,size,cn,color='21384A',latin='Calibri'):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.color.rgb = rgb(color)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),cn)


def paint(file,label):
    doc = Document(file)
    sec = doc.sections[0]
    sec.page_width,sec.page_height = Mm(210),Mm(297)
    sec.left_margin,sec.right_margin = Mm(22),Mm(22)
    sec.top_margin,sec.bottom_margin = Mm(22),Mm(21)
    for key in ('Normal','Body Text','First Paragraph','Compact','Caption','Hyperlink','Source Code'):
        if key not in doc.styles:
            continue
        st = doc.styles[key]
        code = key=='Source Code'
        char_style(st,8.5 if code else 10.5,'宋体','106780' if key=='Hyperlink' else '20364A',
                   'Consolas' if code else 'Calibri')
        if hasattr(st,'paragraph_format'):
            st.paragraph_format.line_spacing = 1.29
            st.paragraph_format.space_after = Pt(5)
    for i in (1,2,3,4):
        st = doc.styles['Heading '+str(i)]
        char_style(st,[20,15,12,11][i-1],'微软雅黑','124865' if i<3 else '067664')
        st.font.bold = True
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(10)
        st.paragraph_format.space_after = Pt(6)
    for p in doc.paragraphs:
        if p.style.name.startswith('Heading') and p.text.startswith('附录'):
            p.paragraph_format.page_break_before = True
        if p._p.xpath('.//w:drawing'):
            p.paragraph_format.keep_with_next = True
            p.alignment = 1
    for table in doc.tables:
        for i,row in enumerate(table.rows):
            pr = row._tr.get_or_add_trPr()
            pr.append(OxmlElement('w:cantSplit'))
            if not i:
                pr.append(OxmlElement('w:tblHeader'))
            for c in row.cells:
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'),'174A65' if not i else ('F1F6F8' if i%2 else 'FFFFFF'))
                c._tc.get_or_add_tcPr().append(shade)
                for p in c.paragraphs:
                    p.paragraph_format.space_before = Pt(2.5)
                    p.paragraph_format.space_after = Pt(2.5)
                    p.paragraph_format.line_spacing = 1.1
                    for r in p.runs:
                        r.bold = i==0
                        r.font.name='Calibri'
                        r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑')
                        r.font.size = Pt(8.5 if len(row.cells)>=7 else 9)
                        r.font.color.rgb = rgb('FFFFFF' if not i else '173650')
    h = sec.header.paragraphs[0]
    h.text = 'SIMAI      /      数据中心网络通信研究      ·      '+label
    f = sec.footer.paragraphs[0]
    f.text = '仿真实验与理论分析      /      2026.12                                                          '
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'),'PAGE')
    f._p.append(field)
    for p in (h,f):
        for r in p.runs:
            r.font.size=Pt(9)
            r.font.color.rgb=rgb('256680')
            r.font.name='Calibri'
            r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑')
    doc.core_properties.author = ''
    doc.core_properties.title = doc.paragraphs[0].text
    doc.save(file)
    with zipfile.ZipFile(file) as z:
        xml = z.read('word/document.xml').decode()
        if z.testzip() or not doc.tables or 'm:oMath' not in xml or '<w:drawing>' not in xml:
            raise ValueError('incomplete manuscript '+file.name)
        if str(Path.home()) in xml or str(Path.home()) in z.read('word/_rels/document.xml.rels').decode():
            raise ValueError('nonportable path')
    print(file.name,len(doc.tables),'tables',len(doc.paragraphs),'paragraphs',xml.count('<m:oMath>'),'equations')


def make(keys):
    BUILD.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    pandoc = shutil.which('pandoc') or str(BUILD/'pypandoc/files/pandoc')
    for key in keys:
        text,charts = source(key)
        cfg = os.environ.copy()
        local = ROOT/'build/browser/tmp/chromium'
        if local.exists():
            cfg.setdefault('CHROME',str(local))
        subprocess.run(['node',ROOT/'tools/paper_charts.cjs',*charts],cwd=ROOT,env=cfg,check=True)
        dest = OUT/(key+'.docx')
        subprocess.run([pandoc,'--from','markdown+tex_math_dollars','-t','docx','--fail-if-warnings',
                        '--resource-path',str(BUILD),'-o',dest],input=text,text=True,cwd=BUILD,check=True)
        paint(dest,EDITIONS[key][0])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='*')
    make(parser.parse_args().keys or list(EDITIONS))
