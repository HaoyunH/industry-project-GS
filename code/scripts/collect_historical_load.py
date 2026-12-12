"""Retrieve original-linked ERCOT 2007–2020 native load archive files."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin
import requests,re,json,hashlib
from concurrent.futures import ThreadPoolExecutor
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_physical_history/raw'
class Links(HTMLParser):
 def __init__(self):super().__init__();self.rows=[];self.href=None;self.text=[]
 def handle_starttag(self,tag,attrs):
  if tag=='a':self.href=dict(attrs).get('href');self.text=[]
 def handle_data(self,data):
  if self.href:self.text.append(data)
 def handle_endtag(self,tag):
  if tag=='a' and self.href:self.rows.append((self.href,' '.join(self.text)));self.href=None

def main():
 OUT.mkdir(parents=True,exist_ok=True);url='https://www.ercot.com/gridinfo/load/load_hist';r=requests.get(url,timeout=30);r.raise_for_status();(OUT/'load_archive_page.html').write_text(r.text);parser=Links();parser.feed(r.text);jobs=[]
 for year in range(2007,2021):
  found=[(urljoin(url,href),txt) for href,txt in parser.rows if re.search(r'\b'+str(year)+r'\b.*Hourly Load',txt,re.I)]
  if len(found)!=1:raise ValueError((year,found))
  link,label=found[0];ext=Path(link.split('?')[0]).suffix;target=OUT/f'native_load_{year}{ext}';jobs.append((year,link,label,target))
 def one(job):
  year,url,label,p=job
  if not p.exists():
   response=requests.get(url,timeout=90);response.raise_for_status();p.write_bytes(response.content);headers={k:v for k,v in response.headers.items() if k.lower() in ['last-modified','etag','content-type']}
  else:headers={}
  record=dict(year=year,url=url,label=label,path=str(p.relative_to(B)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),headers=headers,retrieved_at=str(__import__('datetime').datetime.now(__import__('datetime').timezone.utc)));print(year,p.stat().st_size,flush=True);return record
 with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(one,jobs))
 (OUT/'load_source_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
