"""Fetch primary papers for local reading only. Logs title, byte digest and URL."""
from pathlib import Path
import hashlib, csv, sys, time
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import fitz

base=Path(__file__).resolve().parents[1]/'papers'
(base/'local').mkdir(exist_ok=True)
def get(row):
    url=row['url']
    key=row['key']
    file=base/'local'/f'{key}.pdf'
    for attempt in range(4):
        try:
            if not file.is_file():
                # Some university repositories serve an HTML landing page to browsers.
                request=Request(url) if attempt%2 else Request(url, headers={'User-Agent':'Mozilla/5.0 (X11; Linux x86_64)'})
                with urlopen(request,timeout=22) as response:
                    content=response.read(24*1024*1024)
                    if not content.startswith(b'%PDF-'):raise ValueError('not PDF')
                file.write_bytes(content)
            with fitz.open(file) as doc:
                pages=[p.get_text() for p in doc]
                full='\n'.join(f'=== PDF {j+1} ===\n{x}' for j,x in enumerate(pages))
                file.with_suffix('.txt').write_text(full)
                title=doc.metadata.get('title','') or pages[0].strip()[:110].replace('\n',' ')
            print(key,len(pages),title[:110],flush=True)
            return [key,url,len(pages),hashlib.sha256(file.read_bytes()).hexdigest(),title]
        except Exception as ex:
            err=str(ex)
            if attempt<3:time.sleep(1+attempt)
    print(key,err,flush=True)
    return [key,url,0,'',err]
if __name__=='__main__':
    with (base/'sources.tsv').open() as f: sources=list(csv.DictReader(f,delimiter='\t'))
    with ThreadPoolExecutor(3) as pool:res=list(pool.map(get,sources))
    with (base/'retrieval.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow(['paper','requested_pdf','pages','sha256','pdf_title_or_first_lines'])
        w.writerows(res)
