"""Apply two auditable fixes only to the staged SimAI network tree."""
import sys
from pathlib import Path

orig=Path(sys.argv[1])/'ns-3-alibabacloud/simulation/src/point-to-point/model'
dest=Path(sys.argv[2])/'src/point-to-point/model'
def patch(name,replacements):
    s=(orig/name).read_text()
    for a,b in replacements:
        if s.count(a)!=1:
            raise RuntimeError(f'Unexpected upstream layout for {name}: {a!r}')
        s=s.replace(a,b)
    p=dest/name
    if p.read_text()!=s:
        p.write_text(s)

# The working set for m_bytes alone would be 32 MiB/switch. These studies
# never use >128 physical ports. Reject oversize switches, do not truncate.
patch('switch-node.h',[('pCnt = 1025;', 'pCnt = 129;')])
before='IntHeader *ih = (IntHeader*)&buf[PppHeader::GetStaticSize() + 20 + 8 + 6];'
after='''// SimpleSeqTsHeader carries a 64-bit sequence number and a 16-bit PG.
            const size_t intlen=IntHeader::GetStaticSize();
            const size_t off=PppHeader::GetStaticSize()+20+CustomHeader::GetUdpHeaderSize()-intlen;
            IntHeader tmp;
            NS_ABORT_MSG_IF(off+intlen>p->GetSize() || intlen>sizeof(tmp), "bad INT bounds");
            if(intlen) std::memcpy(static_cast<void*>(&tmp),buf+off,intlen);
            IntHeader *ih=&tmp;'''
patch('switch-node.cc',[
    ('#include "switch-node.h"','#include <cstring>\n#include "switch-node.h"'),
    (before,after),
    ('m_u[ifIndex] = newU;\n\t\t\t}',
     'm_u[ifIndex] = newU;\n\t\t\t}\n            if(intlen && (m_ccMode==3 || m_ccMode==10)) std::memcpy(buf+off,ih,intlen);'),
    ('int idx = GetOutDev(p, ch);',
     'NS_ABORT_MSG_IF(GetNDevices()>pCnt, "switch port count exceeds 128");\n\tint idx = GetOutDev(p, ch);')])
