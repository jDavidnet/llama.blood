from pathlib import Path
from struct import unpack
def header(p):
 with open(p,'rb') as f:
  def val(fmt):return unpack('<'+fmt,f.read(__import__('struct').calcsize('<'+fmt)))[0]
  def string():return f.read(val('Q')).decode()
  def read(k):
   if k==8:return string()
   if k==9:
    t,n=val('I'),val('Q')
    if t==11 or t==10 or t==4 or t==5:return [read(t) for _ in range(n)]
    if t==8:
     for _ in range(n):f.seek(val('Q'),1)
    else:f.seek(n*__import__('struct').calcsize('<'+'BbHhIif?xxQqd'[t]),1)
    return n
   return val('BbHhIif?xxQqd'[k])
  assert f.read(4)==b'GGUF' and val('I')==3
  nt,nk=val('Q'),val('Q')
  kv={string():read(val('I')) for _ in range(nk)}
  ts=[]
  for i in range(nt):
   name=string(); shape=[val('Q') for _ in range(val('I'))]; typ=val('I'); off=val('Q')
   ts.append((off,name,shape,typ))
  align=kv.get('general.alignment',32);base=(f.tell()+align-1)//align*align
  return kv,sorted(ts),base
if __name__=='__main__':
 for p in Path().glob('*.gguf'):
  kv,ts,base=header(p)
  print(p,len(ts),base,[(k,v) for k,v in kv.items() if ('expert' in k or k.endswith(('architecture','block_count','embedding_length')))])
  print(ts[:4],ts[-2:])
  print([t for t in ts if 'exps' in t[1]][:5])
