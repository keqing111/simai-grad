"""Download the public, pinned expert-ID archive without storing text or prompts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import time
from src.lab import ROOT

BASE = ROOT/'runs/expert_trace/input'
REPO = 'https://huggingface.co/datasets/whitebadlabs/moe-routing-traces'
VERSION = '7dd8d9cca234d89d4a39fe714855a04beff48477'
URL = REPO+'/resolve/'+VERSION+'/qwen3moe/qwen3moe_v1.'
SIZE = 461409578
BLOCK = 8*1024**2
EXPECTED = dict(json='692b40752e429848f1182f0d4bd5abd23e68d94a2fb02c87ca4d931b241bfa11',
                npz='e9e4333e5b52539b10d6d49f8a944e219c3626c2b6c69660adfe29c789e7e48a')


def checkfile(ext):
    path = BASE/('raw.'+ext)
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(BLOCK),b''):
            digest.update(chunk)
    return digest.hexdigest()==EXPECTED[ext]


def block(i):
    start,end = i*BLOCK,min(SIZE,(i+1)*BLOCK)
    out = BASE/f'chunk{i}.part'
    if out.exists() and out.stat().st_size==end-start:
        return out
    for t in range(5):
        r = subprocess.run(['curl','-fsSL','-r',f'{start}-{end-1}','--max-time','40',
                            '--connect-timeout','10','--max-filesize',str(end-start),
                            URL+'npz','-o',str(out)])
        if not r.returncode and out.stat().st_size==end-start:
            print(i,flush=True)
            return out
        time.sleep(2+t)
    raise ValueError('incomplete chunk '+str(i))


def prepare():
    BASE.mkdir(exist_ok=True,parents=True)
    if not checkfile('json'):
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','45',URL+'json',
                        '-o',str(BASE/'raw.json')],check=True)
    if not checkfile('npz'):
        with ThreadPoolExecutor(5) as pool:
            chunks = list(pool.map(block,range((SIZE+BLOCK-1)//BLOCK)))
        with (BASE/'raw.npz').open('wb') as f:
            for item in chunks:
                f.write(item.read_bytes())
        for item in chunks:
            item.unlink()
    if not all(map(checkfile,EXPECTED)):
        raise ValueError('source hash mismatch')
    print('Verified Whitebad Labs Qwen3 expert trace',VERSION)


if __name__=='__main__':
    prepare()
