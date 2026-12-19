"""Offline replay of trace summaries. All latencies in us relative to release."""
from report96 import D,read,table,fmt,pair,CROSS
from pathlib import Path
import json,sys,zipfile
out=D/'results'
def collect(path):
 rows,cfg=read(path)
 it=iter(rows)
 retries=0
 rounds=[]
 for line in path.open():
  x=json.loads(line)
  if 'it' in x:
   retries+=x.get('calibration_retries',0)
   rounds.append(x['rank'])
   continue
  a=next(it)
  assert a['case']==x['case']
  rs=[r for rr in rounds for r in rr]
  p=lambda fn:pair([fn(r) for r in rs])
  peak=lambda fn:pair([max(fn(r) for r in rr) for rr in rounds])
  a['pair_max']=peak(lambda r:max(r['ready'][:2]))
  a['e1_first']=p(lambda r:r['first'][1])
  a['post0']=p(lambda r:r['ready'][0]-r['submit'][0])
  a['rank0_late']=sum(max(r['first'][0] for r in rr)>25 for rr in rounds)
  a['retries']=retries
  retries=0
  a['first_two_min']=p(lambda r:min(r['ready'][:2]))
  a['first_two_min_max']=peak(lambda r:min(r['ready'][:2]))
  a['first_two_gain']=p(lambda r:max(0,r['ready'][0]-r['ready'][1]))
  a['gap_from_first_to_both']=p(lambda r:abs(r['ready'][0]-r['ready'][1]))
  a['e1_before_e0_pct']=round(100*sum(r['ready'][1]<r['ready'][0] for r in rs)/len(rs),2)
  a['scatter_by_host']=[pair([r['e0diag']['scatter'] for rr in rounds for r in rr[i:i+8]]) for i in range(0,64,8)]
  a['late_host']=[sum(max(r['e0diag']['scatter'] for r in rr[i:i+8])>25 for rr in rounds) for i in range(0,64,8)]
  a['meta0']=p(lambda r:r['meta'][0])
  a['meta1']=p(lambda r:r['meta'][1])
  a['end_with_cq']=peak(lambda r:max(r['end'],r.get('split',{}).get('tx_done',0)))
  if 'split' in rs[0]:
   mode,_,nr,_,lane=a['config']
   for rr in rounds:
    for i,r in enumerate(rr):
     t=r['split'];n=1+(i%3==0)
     expected=[n*sum(mode!=14 and (dst//32!=i//32 if mode in (18,20,24) else dst//8!=i//8) for dst in range(j,64,16)) for j in range(16)]
     assert t['nrx']==(nr or 32) and t['wqes_per_sender']==expected
     assert t['first_post']<=t['last_built']<=t['tx_done']
     if mode!=14:assert t['first_post']<=t['db_first']<=t['db_last']<=t['tx_done']
   a['tx']={k:p(lambda r:r['split'][k]) for k in ('init','first_post','last_built','first_rx','tx_done','db_first','db_last') if rs[0]['split'][k]!=None}
   a['tx']['lane_rows']= [sum(sum(r['split']['wqes_per_sender'][j] for j in range(16) if ((j%4==i%4) if lane==0 else True)==narrow) for i,r in enumerate(rounds[0])) for narrow in (False,True)]
   a['tx']['wqes']=sum(r['wqes'] for r in rounds[0])
   a['tx']['cq_later']=sum(r['split']['tx_done']>r['end'] for r in rs)
  rounds=[]
 return dict(cfg=cfg,rows=rows)
def emit(tags):
 lines=['# GLM5.5 BS96 · EP64 分核与 URMA 合包实验','',
 '每项为 P50 / P95。时间从对齐放行起算，单位 µs。单卡列将所有卡和所有轮次合并统计。慢卡列在每轮内取最晚值，再对轮次取分位数。e0、e1 全齐先在每张卡取两个时刻的最大值。没有剔除长尾轮次。','',
 '## 配置和边界','',
 '- pull3 是 3 槽 Pull，pull8w4 为 8 槽、专家滑动窗口 4。p24 由原来的通信核推送 e0 并接收，e1–e8 Pull。所有新配置用 16 个已完成分桶的 AIV0 发 e0，每核对应 4 个目的 rank。后缀 N 表示 N 个 AIV1 核收 e0，同时另 32−N 个核拉 e1。后缀 0 表示 32 核先收 e0 再拉 e1。各核完成自己的任务后自行加入 e2–e8。e0 和 e1 分别根据实际参与的核数判断进度。',
 '- mte 使用 MTE3。dual 使用双端点，默认按 rank 错开 12 个宽端点和 4 个窄端点发送核。two 仅用两口端点。两种模式的同机写仍用 MTE3。cross 仅跨半区用两口端点推送，同半区保留 Count 和路由，接收端 Pull。没有采集物理端口计数，端点分布由程序配置及每核提交的 WQE 数核对。',
 '- URMA 每行先在本卡 GM 拼出 7424 B 的 Token、Scale 和带填充的包尾，再提交一个 WRITE。每发送核末尾一次门铃，附带一个 checkpoint。收端仍检查所有有效字节再拷贝到最终地址，包尾仅用于前缀。初始化耗时为每卡 16 核中的最长初始化时长。首次准备包含同机路径，门铃只统计 URMA。最后 CQ 计入发送端收尾，检查其是否晚于接收就绪。',
 '- 默认每核遍历 64 个 peer。pre 每轮在计时前保存当前 Jetty 状态，在计时内恢复并重新核对队列进度，是上限试验。fast 在计时内仅初始化本核对应的四个目标，仍构建完整队列上下文。不会把 pre 的收益记为真实算子加速。',
 '- 每卡跨机有效数据量固定为 672 × 7392 B。单卡带宽从本卡首行开始到所有专家就绪，全网窗口带宽用全网最早首行至最后就绪，放行带宽用对齐放行至全网最后就绪，均按单卡有效数据折算，单位 GB/s/卡。Push 和 Pull 起跑点不同，跨方案优先看放行至就绪。',
 '- 测试只覆盖 Balanced 路由下的 Metadata 和 Dispatch。每轮验证 Token、Scale、动态前缀、路由权重、分核进度与 WQE 数。不含 GMM、SwiGLU、Combine 和权重流量。','']
 obj={}
 files=[]
 for tag in tags:
  f=out/(tag+'.jsonl')
  files.extend([f,f.with_suffix('.config.json')])
  d=collect(f);obj[tag]=d;cfg=d['cfg'];rows=d['rows']
  lines+=['## '+tag,'',f"每组预热 {cfg['warmup']} 轮，采集 {cfg['rounds']} 轮。起止全卡空闲 {cfg['free_start']} / {cfg['free_end']}，中间占用未持续监控。",'']
  if not all(cfg['nodes_ok']):lines += [f"此批中途退出，仅纳入完整组，另有 {cfg['excluded_partial_rounds']} 轮不完整配置。",'']
  lines+=table(['配置','e0 单卡','e1 单卡','e0+e1 单卡','前四单卡','e0 慢卡','e0+e1 慢卡','全齐慢卡','含发送收尾慢卡'],[[a['case']]+[fmt(y) for y in (a['ready'][0],a['ready'][1],a['prefix_done'][1],a['e0_to_e3'],a['ready_max64'][0],a['pair_max'],a['all_ready'],a['end_with_cq'])] for a in rows])
  lines+=['','### 发送与接收时间点','']+table(['配置','初始化耗时','e0 准备首行','首门铃','末门铃','发送收尾','e0 前缀','e0 接收首行','e1 首行','e1 前缀','两端点 WQE 宽/窄'],[[a['case'],fmt(t['init']) if 'init' in t else '—',fmt(a['first'][0])]+[fmt(t[k]) if k in t else '—' for k in ('db_first','db_last','tx_done')]+[fmt(a['meta0']),fmt(t['first_rx']) if 'first_rx' in t else '—',fmt(a['e1_first']),fmt(a['meta1']),'/'.join(map(str,t['lane_rows'])) if t.get('wqes') else '—'] for a in rows for t in [a.get('tx',{})]])
  lines+=['','### 带宽','']+table(['配置','单卡','全网窗口','放行带宽'],[[a['case']]+[fmt(a[k]) for k in ('rank_bw','global_bw','end_to_end_bw')] for a in rows])
  lines+=['','### 两专家的最早可用时间','',
   '仅做调度假设，未运行 GMM。用同一卡、同一轮的 min(e0,e1) 估算允许任意一个先被消费时的输入就绪下界。提前量按同一样本计算，未扣调度成本及权重和共享专家依赖。','']
  lines+=table(['配置','固定 e0','两者取早','配对提前量','两者间隔','每卡取早再取慢卡'],[[a['case'],fmt(a['ready'][0])]+[fmt(a[k]) for k in ('first_two_min','first_two_gain','gap_from_first_to_both','first_two_min_max')] for a in rows])
  lines+=['','### 启动与先后关系','',
   '各节点列为本节点任一卡的 e0 观察核分桶结束超过 25 µs 的轮数。只作抖动提示，不据此筛除样本。校准重试只统计记录在正式轮次中的发射前重试。','']
  lines+=table(['配置','e1 早于 e0 的单卡比例','校准重试次数']+[str(i) for i in range(8)],[[a['case'],str(a['e1_before_e0_pct'])+'%',str(a['retries'])]+list(map(str,a['late_host'])) for a in rows])
  for k,label in [('ready','单卡就绪'),('ready_max64','每轮慢卡就绪'),('prefix_done','从 e0 到当前专家全部就绪'),('first','首行准备'),('metadata','前缀发布前'),('prefix_bw','从 e0 到当前专家累计带宽')]:
   lines+=['','### '+label,'']+table(['配置']+['e'+str(i) for i in range(9)],[[a['case']]+list(map(fmt,a[k])) for a in rows])
  lines+=['']
  for a in rows: print(a['case'],*[round(y[0],2) for y in [a['ready'][0],a['ready'][1],a['prefix_done'][1],a['e0_to_e3'],a['all_ready'],a['end_with_cq']]])
 md=out/'split96.md';js=out/'split96.json'
 md.write_text('\n'.join(lines),encoding='utf8');js.write_text(json.dumps(obj,indent=2))
 zpath=out/'split96-evidence.zip'
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in files+[md,js]:z.write(f,f.name)
 with zipfile.ZipFile(zpath) as z:assert z.testzip() is None
if __name__=='__main__':
 assert sys.argv[1:]
 emit(sys.argv[1:])
