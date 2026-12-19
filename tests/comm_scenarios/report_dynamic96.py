"""python -B report_dynamic96.py [dyn-results/b*.jsonl]. No device required."""
from pathlib import Path
import json,sys,collections,statistics
from dispatch96 import pair
ROOT=Path(__file__).resolve().parent
# Measured by args.routed_tile in GLM96-Dispatch/nzlight_rank0000_timer.json.
ABS=[30.537,38.426,50.148,57.828,79.430,83.598,101.865,117.509,141.763]
def audit():
 p=ROOT.parents[3]/'outputs/GLM96-Dispatch/nzlight_rank0000_timer.json'
 if p.exists():
  data=json.loads(p.read_bytes())['traceEvents']
  assert [min(x['ts'] for x in data if x['name'].startswith('AIC_GMM1_ISSUE_') and x['args']['routed_tile']==i) for i in range(9)]==ABS
def groups(f):
 batch=[]
 for l in f.open():
  a=json.loads(l)
  if 'rank' in a:
   assert a['it']==len(batch) and len(a['rank'])==64
   batch.append(a['rank'])
  else:
   assert len(batch)==a['rounds'] and batch
   yield a,batch
   batch=[]
 assert not batch
def calc(d,b):
 a=sum(b,[])
 def need(r):return max(t-ABS[i]+ABS[0] for i,t in enumerate(r['ready']))
 def mm(fn):return pair([max(fn(x) for x in s) for s in b])
 def q(fn):return pair([fn(x) for x in a])
 def f(k):return pair([x[k] for x in a if x[k]!=None]) if any(x[k]!=None for x in a) else None
 def bw(s):return sum(x['cross'] for x in s)*7.392/64/max(x['end'] for x in s)
 return dict(case=d['case'],rounds=len(b),e0=d['ready'][0],e1=d['ready'][1],e0max=d['ready_max64'][0],e1max=d['ready_max64'][1],
  need=q(need),needmax=mm(need),stall=q(lambda x:need(x)-x['ready'][0]),all=d['all_ready'],
  bw=pair([bw(s) for s in b]),meta=d['meta'][0],bucket=f('bucket'),tx=f('tx'),db=f('db_end'),drain=f('drain'),
  late1=round(sum(x['ready'][1]-x['ready'][0]>ABS[1]-ABS[0] for x in a)/len(a)*100,1),
  limit=dict(collections.Counter(max(range(9),key=lambda i:x['ready'][i]-ABS[i]) for x in a)),
  pfrows=round(statistics.mean(x.get('pf',0) for x in a),2),
  rows=sum(x['rows'][0] for x in a),pushed=sum(x['push'] for x in a),
  spikes=sum(max(x['end'] for x in s)>500 for s in b),experts=d['ready'],worst=d['ready_max64'])
def report(f):
 conf=json.loads(f.with_suffix('.config.json').read_bytes())
 assert all(conf['nodes_ok'])
 data=[calc(d,b) for d,b in groups(f)]
 assert [x['case'] for x in data]==conf['cases']
 print(f.stem,conf['route'],conf['free_start'],conf['free_end'])
 keys='e0 e1 e0max need needmax all bw meta bucket tx db drain'.split()
 print('case',*keys,'late1','spikes')
 for x in data:print(x['case'],*[round(x[k][0],2) if x[k] else '-' for k in keys],x['late1'],x['spikes'])
 return dict(id=f.stem,route=conf['route'],free=[conf['free_start'],conf['free_end']],results=data)
if __name__=='__main__':
 audit()
 files=list(map(Path,sys.argv[1:])) or sorted((ROOT/'dyn-results').glob('b*.jsonl'))
 d=[report(f) for f in files]
 if not sys.argv[1:]:
  (ROOT/'dyn-results/summary.json').write_text(json.dumps(d,indent=1))
  lines=['# 全部测量批次','', '耗时均为 µs，数值为 P50 / P95。e0、e1 和 T 是所有卡的样本，慢卡是每轮最慢值。T 对应历史九专家发射节奏的估计起点。带宽为每轮跨机有效字节折合每卡除以全网最晚就绪时刻。异常轮数指全网最晚就绪超过 500 µs，仍保留在统计中。','']
  def fmt(v):return ' / '.join(f'{z:.2f}' for z in v)
  for run in d:
   lines += [f"## {run['id']} · {run['route']} · 每项 {run['results'][0]['rounds']} 轮", '', '起止全卡空闲 '+str(run['free']), '',
     '| 方案 | e0 | e1 | e0 慢卡 | T | T 慢卡 | 全网就绪 | GB/s/卡 | e1 超时占比 | 异常轮数 |',
     '|---|---|---|---|---|---|---|---|---|---|']
   for z in run['results']:
    lines.append('| '+z['case']+' | '+' | '.join(fmt(z[k]) for k in ['e0','e1','e0max','need','needmax','all','bw'])+f" | {z['late1']}% | {z['spikes']} |")
   lines+=['','| 方案 | '+' | '.join('e'+str(i) for i in range(9))+' |','|---|'+'---|'*9]
   for z in run['results']:lines.append('| '+z['case']+' | '+' | '.join(fmt(v) for v in z['experts'])+' |')
   lines.append('')
  (ROOT/'dyn-results/ALL.md').write_text('\n'.join(lines),encoding='utf-8')
