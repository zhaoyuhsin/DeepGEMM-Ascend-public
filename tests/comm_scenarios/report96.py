"""Recompute all metrics from the recorded per-rank data. No device access."""
import sys, json, zipfile, statistics
from pathlib import Path
from dispatch96 import CASES, summary, pair, CROSS, incoming, H, SF
# Balanced remote counts vary by destination host, even for equal total rows.
def expert_bytes(rank):
 counts=[0]*9
 for e,s,_ in incoming(rank):
  if s//8!=rank//8:counts[e]+=H+SF
 assert sum(counts)==CROSS
 return counts
REMOTE=[expert_bytes(rank) for rank in range(64)]
D=Path(__file__).resolve().parent
def read(f):
 cfg=json.loads(f.with_suffix('.config.json').read_bytes())
 assert len(cfg['nodes_ok'])==8
 interrupted=not all(cfg['nodes_ok'])
 groups=[];rounds=[]
 for line in f.open(encoding='utf8'):
  a=json.loads(line)
  if 'it' in a:
   assert a['it']==len(rounds) and len(a['rank'])==64
   assert all(r['valid'] and r['errors']==0 and r['span']>0 and max(r['ready'])==r['end'] for r in a['rank'])
   assert a['case']==cfg['cases'][len(groups)]
   rounds.append(a['rank'])
   continue
  assert len(rounds)==a['rounds']==cfg['rounds']
  assert a['case']==cfg['cases'][len(groups)] and tuple(a['config'])==CASES[a['case']]
  rec=summary(rounds)
  assert all(a[k]==v for k,v in rec.items())
  # One common time window, including rank-to-rank launch dispersion.
  a['global_bw']=pair([CROSS/1000/(max(r['end'] for r in rs)-min(min(r['first']) for r in rs)) for rs in rounds])
  a['global_span']=pair([max(r['end'] for r in rs)-min(min(r['first']) for r in rs) for rs in rounds])
  a['per_rank_end']=pair([r['end'] for rs in rounds for r in rs])
  a['e0_to_e3']=pair([max(r['ready'][:4]) for rs in rounds for r in rs])
  a['expert_bw']=[pair([REMOTE[i][e]/1000/(r['ready'][e]-r['first'][e])
                       for rs in rounds for i,r in enumerate(rs)]) for e in range(9)]
  a['prefix_bw']=[pair([sum(REMOTE[i][:e+1])/1000/(max(r['ready'][:e+1])-min(r['first'][:e+1]))
                       for rs in rounds for i,r in enumerate(rs)]) for e in range(9)]
  assert a['prefix_bw'][-1]==a['rank_bw']
  a['prefix_done']=[pair([max(r['ready'][:e+1]) for rs in rounds for r in rs]) for e in range(9)]
  a['min_first']=pair([min(min(r['first']) for r in rs) for rs in rounds])
  a['late_first_rounds']=sum(min(min(r['first']) for r in rs)>25 for rs in rounds)
  a['span0']=pair([r['ready'][0]-r['first'][0] for rs in rounds for r in rs])
  a['rank_max_span']=pair([max(r['span'] for r in rs) for rs in rounds])
  groups.append(a);rounds=[]
 if interrupted:
  assert groups and len(groups)<=len(cfg['cases'])
  cfg['excluded_partial_rounds']=len(rounds)
 else:assert not rounds and len(groups)==len(cfg['cases'])
 return groups,cfg
def fmt(a):return ' / '.join(f'{x:.2f}' for x in a)
def table(titles,rows):
 return ['| '+' | '.join(titles)+' |','|---'+'|---:'*(len(titles)-1)+'|']+['| '+' | '.join(row)+' |' for row in rows]
def make(fs):
 out=D/'results'
 text=['# GLM5.5 EP64 BS96 · L2 Dispatch','',
 'Balanced，576 个路由专家，TopK 8，每卡 9 个专家，32 个发送元数据的核和 32 个通信核。单卡接收 768 行，其中跨机 672 行。每行 7168 B Token 和 224 B Scale。每卡跨机有效载荷 4,967,424 B。','',
 '每格为 P50 / P95。时刻相对对齐放行，单位 µs。带宽单位 GB/s/卡，仅统计跨机有效载荷的单向接收量。每轮比较前，检验全部输出字节和所有来源的前缀。','',
 '## 指标口径','',
 '- e0 至 e8 分别以本卡四个进度分片都到 8 时的观察值为准，每个专家由独立的元数据核观察。单卡统计将所有轮次的卡样本汇总。慢卡统计先在同一轮内取最晚值。不同列的慢卡可能不同。',
 '- 全网窗口从所有卡中最早开始处理首行算起，到最晚卡的所有专家就绪为止。带宽为每卡跨机有效字节除以这一窗口。首行时间包含本地数据，URMA 包含构造 WQE 的时间。',
 '- 单卡带宽按每卡自己的首行到全部就绪计算。慢卡带宽按每轮最长单卡窗口计算。端到端带宽从时钟对齐放行算起，含 Metadata。',
 '- 测试使用合成非哨兵数据，源数据准备、清槽和连接创建在计时外。计时内有真实的分桶、8B 内联、前缀扫描、行级搬运、原子上报及设备端 Jetty 初始化。未运行 GMM、SwiGLU、Combine 或权重流水。','',
 '- 逐专家带宽按实际来源扣除本机 8 卡，每专家 74–76 条跨机行。单专家窗口起于其首行，止于其就绪，窗口之间会重叠，带宽不可相加。累计窗口从 e0 到当前专家中的最早首行算到它们全部就绪。累计 e8 等于单卡总带宽。','',
 '## 传输差异','',
 '- pull 和 push 为 MTE。read 和 write 为跨机 URMA、机内 MTE。默认按 rank 交错分配两类端点，2port 只指定窄端点，没有读取物理端口计数器。mixed 使用八个窄端点 READ owner，其余用 MTE Pull。g2push 跨半区推送，同半区拉取。',
 '- 名称末尾的 g 表示各核内同半区优先，无全局屏障。w 后的数字是本卡滑动窗口上限。Pack2 预排源 Token 使同源两行连续，改变了行分配，不计入预排成本。按 Token 和 Scale 两路分别提交。',
 '- Push 在收端逐字检查哨兵并拷贝，当前实现会在校验之前排空本核写流水。URMA 各核按专家等待 checkpoint。它们的时间包含这些协议成本，不能代指传输硬件上限。',
 '- full 诊断模式的完成等待会改变流水。light 模式不为 MTE Pull 额外逐专家排空。零时间点与从首核入口起算的真实算子 trace 有差别。','']
 allres={}
 for f in fs:
  rows,cfg=read(f)
  allres[f.stem]=dict(config=cfg,summary=rows)
  text += ['## '+f.stem,'',f"每组预热 {cfg['warmup']} 轮，测量 {cfg['rounds']} 轮。探针模式 {'full' if cfg['full'] else 'light'}。启动时全空闲 {cfg['free_start']}，退出时全空闲 {cfg['free_end']}。仅记录起止占用。",'']
  text += [f"放行前预留 {cfg.get('lead_us',70000)/1000:g} ms。预留时间不进入指标。每轮检查所有 rank 都在预约时刻之前进入等待。",""]
  if not all(cfg['nodes_ok']):
   text += [f"本批中途退出。只列中断前已完成并校验的 {len(rows)} 组。下一组的 {cfg['excluded_partial_rounds']} 轮及其余未运行配置不参与统计。",""]
  text+=table(['配置','e0 单卡','e0–e3 全齐单卡','全部就绪单卡','全部就绪慢卡','单卡带宽','慢卡带宽','全网窗口带宽','端到端带宽'],[[a['case'],fmt(a['ready'][0])]+[fmt(a[k]) for k in ('e0_to_e3','per_rank_end','all_ready','rank_bw','slowest_bw','global_bw','end_to_end_bw')] for a in rows])
  text+=['','### 启动与搬运窗口','', '25 µs 只用来标记整轮首行都晚发的情况，保留全部样本。各时间差在同一卡同一轮内先做差，再统计百分位。Push 首行起点含发端动作。','']
  text+=table(['配置','全网最早首行','最早首行超过 25 µs 的轮数','e0 前缀打点','e0 首行','e0 首行至就绪','最长单卡搬运窗口','全网搬运窗口'],[[a['case'],fmt(a['min_first']),str(a['late_first_rounds']),fmt(a['metadata'][0]),fmt(a['first'][0]),fmt(a['span0']),fmt(a['rank_max_span']),fmt(a['global_span'])] for a in rows])
  for title,key in [('各专家就绪，单卡','ready'),('各专家就绪，每轮最慢卡','ready_max64'),('从 e0 到当前专家全部就绪，单卡','prefix_done'),('单个专家的有效带宽，GB/s/卡','expert_bw'),('从 e0 到当前专家的累计有效带宽，GB/s/卡','prefix_bw'),('前缀发布前打点，单卡','metadata'),('首行发起，单卡','first'),('最后一次搬运提交或接收拷贝，单卡','last'),('最后进度提交，单卡','submit')]:
   text+=['','### '+title,'']+table(['配置']+['e'+str(i) for i in range(9)],[[a['case']]+[fmt(v) for v in a[key]] for a in rows])
  text+=['']
  print(f.stem,len(rows),'validated')
  for a in rows:print(a['case'],*[round(v[0],2) for v in (a['ready'][0],a['e0_to_e3'],a['per_rank_end'],a['all_ready'],a['rank_bw'],a['global_bw'])])
 (out/'BS96.md').write_text('\n'.join(text)+'\n',encoding='utf8')
 (out/'summary.json').write_text(json.dumps(allres,indent=2))
 with zipfile.ZipFile(out/'BS96-evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in [*fs,*[f.with_suffix('.config.json') for f in fs],out/'BS96.md',out/'summary.json']:
   z.write(f,f.name)
 with zipfile.ZipFile(out/'BS96-evidence.zip') as z:assert z.testzip() is None
if __name__=='__main__':
 assert sys.argv[1:]
 make([D/'results'/(tag+'.jsonl') for tag in sys.argv[1:]])
