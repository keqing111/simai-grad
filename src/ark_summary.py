"""Publish the ARK reproduction chapter directly from the audited result tables."""
from . import review,synthesis
from .lab import ROOT
from .document import Book
from .timeline import verify_ark
from .receipts import verify


def make(target=ROOT/'reports'):
    verify('paper')
    comparison=verify_ark()
    output=Book(target)
    review.ark_pages(output)
    synthesis.replication_gap(output,comparison)
    markdown='\n\n---\n\n'.join(f'## {i}　{title}\n\n*{section}*\n\n{content}'
                                         for i,(section,title,content,_) in enumerate(output.pages,1))
    page=('# 分离式推理中 ARK 路径预留的原字节量复验\n\n'
          '两叶四脊，14 次仿真，每次 1,000 个请求。单个种子用于核对论文量级与趋势。'
          '[逐次审计](../results/receipts/paper.csv)与[仿真汇总](../results/audit/paper.csv)记录所用程序与输入摘要。'
          '在项目根目录运行 `python3 -m src.ark_summary` 可从公开数据重建本页。\n\n')
    (target/'ark.md').write_text(page+markdown.replace('通过后文的释放规则对照','通过[释放规则对照](../docs/ark-release.md)')+'\n')


if __name__=='__main__':make()
