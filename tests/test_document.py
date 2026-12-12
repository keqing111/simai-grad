from pathlib import Path
import pytest


def test_figures_and_links_portable(tmp_path):
    from src.document import Book
    from src.graphics import network
    b=Book(tmp_path)
    diagram=b.figure('network',network(),'共享链路示意')
    b.page('研究方法','路径与接收端',f'这是实验报告，见[详细文本](../docs/model.md)。\n\n{diagram}')
    md,html=b.compose()
    assert '](figures/network.svg)' in md
    assert 'https://github.com/keqing111/simai-grad/blob/research/simai-lab/docs/model.md' in html
    assert (tmp_path/'figures/network.svg').exists()
    with pytest.raises(ValueError):b.figure('network',network(),'重复')
    with pytest.raises(ValueError):b.page('研究方法','路径与接收端','重名')


def test_pdf_one_page_and_readable_when_report_dependencies_present(tmp_path):
    from src.document import Book
    from src.graphics import network
    from src.lab import ROOT
    fitz=pytest.importorskip('fitz')
    pytest.importorskip('weasyprint')
    if not (ROOT/'build/font/NotoSansCJKsc-Bold.otf').exists():pytest.skip('optional Chinese fonts missing')
    b=Book(tmp_path)
    fig=b.figure('network',network(),'共享链路示意')
    b.page('研究方法','路径与接收端',f'这是实验报告。\n\n{fig}')
    b.save('report',pdf=True)
    with fitz.open(tmp_path/'report.pdf') as d:
        assert len(d)==1
        t=d[0].get_text().replace(' ','').replace('\n','')
        assert '路径与接收端' in t and '这是实验报告' in t
