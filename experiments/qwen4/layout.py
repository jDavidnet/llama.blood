"""Write layout.h from the three Q4_K_M shards in the current directory."""
from meta import *
with open(Path(__file__).with_name("layout.h"),"w",newline="\n") as out:
 for i in range(1,4):
  f=next(Path().glob(f'*Q4_K_M-0000{i}*.gguf'))
  kv,ts,base=header(f)
  if i==1:
   for name in ('layer_multipliers','head_offsets','head_vocab_sizes'):
    print('static const uint64_t',name,'[]={',','.join(map(str,kv['qwen4exp.ple.'+name])),'};',file=out)
   print('static void load_weights(std::string path){',file=out)
  print(f'auto p{i}=map_shard(path,{i},{f.stat().st_size}ULL);',file=out)
  for off,name,shape,t in ts:
   n=__import__('math').prod(shape)
   size=n*{0:4,8:34/32,12:144/256,20:18/32,30:2}[t]
   assert base+off+size<=f.stat().st_size
   print(f'add("{name}",p{i}+{base+off}ULL,{int(size)}ULL,{t},{shape[0]},{n//shape[0]});',file=out)
 print('}',file=out)
