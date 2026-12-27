from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'src/ada/tools/convert'))
import deepseek41_exl3 as m
g=m.Gguf(Path(sys.argv[1])/'V41-XQ-EXL3-1214.gguf')
import json; cfg=json.loads(g.kv["deepseek41.config"])["text_config"];dims=[cfg[k] for k in ("num_hidden_layers","n_routed_experts","hidden_size","moe_intermediate_size")]
ex=m.Experts(g,Path(sys.argv[1])/'V41-XQ-EXL3-1214.exl3',*dims)
print(dims,ex.bytes/2**30,ex.count,flush=True)
d=root.parents[1]/'build-ada'/'samples';d.mkdir(exist_ok=True)
seen=set()
with (d/'cases').open('w') as f:
 for p in ex.plan:
  x=p[3]
  key=(160+x[2],160+x[3]) if x else tuple(42 if t==143 else t for t in p[4][::2])
  if key in seen:continue
  seen.add(key);ex.check(p)
  (d/str(len(seen))).write_bytes(ex.blob(p))
  print(len(seen),*key,p[2],file=f)
