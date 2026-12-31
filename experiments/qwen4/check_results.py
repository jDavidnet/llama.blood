"""Check the recorded runs in results/: token counts, the cache counters, and Blood's tokens against llama.cpp's."""
from summary import load,build,prefix
ds=load()
rows=build(ds)
ref=ds['run-blood']['rows'][0]['tokens']
if len(ref)!=256:raise ValueError('length')
for name,d in ds.items():
 if 'blood' in name:
  for r in d['rows']:
   assert r['tokens']==ref
   assert r['hits']<320*278
   assert (r['hits']>0)==('lru' in name)
   assert r['slots']==(128 if 'lru' in name else 0)
 else:
  for r in d['rows']:
   assert r['timings']['cache_n']==0
   assert bool(r['timings'].get('draft_n',0))==('mtp' in name)
   assert len(r['tokens'])==256
 if d['rows'][0]['tokens']!=d['rows'][1]['tokens']:print('repeat diverged',name)
print('verified',len(rows),'requests')
print('Blood and CPU reference common prefix',prefix(ref,ds['run-cpu-mtp']['rows'][0]['tokens']))
print('Smallest common prefix with Blood',min(prefix(ref,r['tokens']) for d in ds.values() for r in d['rows']))
