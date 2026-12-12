"""Download the pinned public FAST'25 traces, locally only."""
import subprocess
from src.fabric import ROOT, TRACE_REV, TRACE_DIGEST, sha

if __name__=='__main__':
    folder=ROOT/'runs/traces'
    folder.mkdir(exist_ok=True,parents=True)
    for key,checksum in TRACE_DIGEST.items():
        url=f'https://raw.githubusercontent.com/kvcache-ai/Mooncake/{TRACE_REV}/FAST25-release/traces/{key}_trace.jsonl'
        target=folder/f'{key}.jsonl'
        if not target.exists():
            tmp=target.with_suffix('.part')
            subprocess.run(['curl','--retry','5','--retry-all-errors','--max-filesize','31457280',
                            '--max-time','80','-fsSL',url,'-o',tmp],check=True)
            if sha(tmp)!=checksum:raise ValueError('trace changed')
            tmp.replace(target)
        if sha(target)!=checksum:raise ValueError(f'wrong digest {target}')
        print(key,checksum,target.stat().st_size)
