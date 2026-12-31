"""Rebuild results.csv from the run-*.json and reverse-*.json files in results/."""
import json,hashlib,csv,struct
from pathlib import Path as P
HERE=P(__file__).resolve().parent
def prefix(a,b):return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
def hashids(a):return hashlib.sha256(struct.pack('<%dI'%len(a),*a)).hexdigest()
def load():
 ds={}
 for path in sorted([*(HERE/'results').glob('run-*.json'),*(HERE/'results').glob('reverse-*.json')]):
  d=json.loads(path.read_text())
  if len(d['rows'])==2:ds[path.stem]=d
 return ds
def build(ds):
 ref=ds['run-cpu-mtp']['rows'][0]
 result=[]
 for name,d in ds.items():
  for i,r in enumerate(d['rows']):
   ts=r.get('timings',{})
   tokens=r['tokens'];assert len(tokens)==256 and r['prompt_ids']==ref['prompt_ids']
   if ts:assert ts['cache_n']==0 and ts['prompt_n']==23 and ts['predicted_n']==256
   requests=320*(23+255)
   last=min((s[0] for s in d['gpu']),default=d['before'][0])
   result.append(dict(name=name,request=i+1,tps=round(r['tps'],3),ttft_ms=round(r['first_ms'],2),
     ready_or_load_ms=round(d.get('ready_ms',r.get('load_ms',0)),2),
     decode_ms=round(ts.get('predicted_ms',r.get('decode_ms',0)),3),gpu_free_start_mib=d['before'][0],gpu_free_min_mib=last,
     gpu_delta_mib=d['before'][0]-last,drafts=ts.get('draft_n',''),accepted=ts.get('draft_n_accepted',''),
     hits=r.get('hits',''),requests=requests if 'hits' in r else '',hit_pct=round(100*r['hits']/requests,3) if 'hits' in r else '',
     upload_gib=round((requests-r['hits'])*3*589824/2**30,3) if 'hits' in r else '',
     matching_prefix_cpu=prefix(ref['tokens'],tokens),matching_prefix_first=prefix(d['rows'][0]['tokens'],tokens),
     token_sha256=hashids(tokens)))
 return result
if __name__=='__main__':
 ds=load();rows=build(ds)
 with open(HERE/'results.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 for r in rows:print(r['name'],r['request'],r['tps'],r['ttft_ms'],r['gpu_delta_mib'],r['matching_prefix_cpu'],r['matching_prefix_first'],r['token_sha256'][:8],r['hit_pct'],r['upload_gib'])
