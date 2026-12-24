from pathlib import Path
import json,time,traceback
r=Path('outputs/stages')
d=Path('outputs/libero_0.8b_3000steps')
def build():
 metrics=d/'metrics_detail.jsonl'
 if not metrics.exists():metrics=r/'metrics_detail.jsonl'
 a=[json.loads(x) for x in metrics.read_text().splitlines() if '"loss"' in x]
 restart=next((i for i in range(1,len(a)) if a[i]['step']<=a[i-1]['step']),None)
 if restart:a=[x for x in a[:restart] if x['step']<=2000]+a[restart:]
 z=a[-1]; step=z['step']
 stages={}
 for i in range(500,3001,500):
  for f in ['summary_video.json','progress.json']:
   p=r/str(i)/f
   if p.exists():
    stages[i]=json.loads(p.read_text())['episodes'];break
 n=sum(map(len,stages.values()))
 status='已从 2000 步恢复' if restart else '2112 步 CUDA 超时 · 最近保存 2000'
 if step==3000:status='训练完成 · 2000 步后为恢复训练'
 h="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>
 body{max-width:1140px;margin:auto;padding:4%;background:#101b2a;color:#e8f2fa;font:15px/1.6 system-ui}h1{font-size:34px;margin:6px 0}small,p,svg text{color:#aec1d6;fill:#aec1d6}b{color:#61e5c1}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px}article,details,main{background:#19293d;padding:16px;border-radius:14px;margin:6px 0}strong{font-size:26px;float:right}table,video,svg{width:100%}td,th{text-align:center;padding:9px;border-radius:6px}td{background:#233750}summary{cursor:pointer}main{overflow:auto}progress{width:100%;accent-color:#55dcb8}svg{font-size:10px}video{border-radius:8px}a{color:#72c4ff}</style><title>RoLT · LIBERO 实验记录</title>"""
 h+=f'<b>ROlt　/　QWEN 3.5 · 0.8B　　RTX 5090</b><h1>从动作预测到任务成功</h1><small>{time.strftime("%Y-%m-%d %H:%M")} 北京时间　·　{status}　·　有效训练记录 {step} / 3000 步</small><h2>01　闭环成功率　<b>{n} / 96 局</b></h2><progress value="{n}" max="96"></progress><main><table><tr><th>训练步<th>空间<th>物体<th>目标<th>长程<th>成功 / 已跑<th>成功率'
 suites=['libero_spatial','libero_object','libero_goal','libero_10']
 base=json.loads(Path('outputs/eval_video/baseline_300steps/summary_video.json').read_text())['episodes']
 for i in [300,*range(500,3001,500)]:
  es=base if i==300 else stages.get(i,[])
  h+=f'<tr><th>{i}'+(' 初版' if i==300 else '')
  for s in suites+[None]:
   g=[x for x in es if not s or x['suite']==s];k=sum(x['success'] for x in g);m=len(g)
   h+=f'<td style="background:rgba(26,186,145,{.13+.62*k/m})">{k}/{m}' if m else '<td>—'
  h+=f'<td><b>{k/m:.1%}</b>'+(' 暂' if m<16 else '') if m else '<td>待测' if (d/f'checkpoint-{i}').exists() else '<td>待训练'
 h+='</table><small>固定抽测 · 每套前 2 个任务 × 前 2 个初态 · 提前规划 3 步 · 非实时。暂为未跑满 16 局。初版单列，不计入 96 局。样本量小，非完整基准。</small></main><h2>02　训练轨迹</h2><section>'
 for key,title,scale in [('loss','训练损失',1),('tok_acc/overall','总词元准确率',100),('tok_acc/digit','数字准确率',100),('tok_acc/grip','夹爪词元准确率',100),('learning_rate','学习率 × 10⁵',1e5),('perf/samples_per_sec','样本 / 秒',1),('tok_loss/digit','数字损失',1),('grad_norm/vision','视觉梯度范数',1),('mem/reserved_gb','预留显存 GB',1)]:
  v=[x[key]*scale for x in a];lo=min(v);hi=max(v);color=['#65e4c0','#87b6ff','#ffc16b'][len(h)%3]
  pts=' '.join(f'{40+280*x["step"]/step:.1f},{120-104*(y-lo)/(hi-lo or 1):.1f}' for x,y in zip(a,v))
  h+=f'<article>{title}<strong style="color:{color}">{v[-1]:.2f}{"%" if scale==100 else ""}</strong><p>起点 {v[0]:.2f}</p><svg viewBox="0 0 330 145"><text y="19">{hi:.2f}</text><text y="122">{lo:.2f}</text>'
  for j in range(500,step+1,500):
   u=40+280*j/step
   h+=f'<path d="M{u} 12V124" stroke="#415571"/><text x="{u-14}" y="139">{j}</text>'
  h+=f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"/></svg></article>'
 h+='</section><p>每 10 步记录一次 · 横轴为训练步 · 准确率来自训练集。续训后曲线保留原始前 2000 步，优化器动量重置。</p><h2>03　仿真回放</h2><p>每个任务展示初态 0 的双视角录像，方块按初态 0、1 排列。绿 ✓ 成功，橙 × 超时。</p>'
 for i,es in stages.items():
  h+=f'<details {"open" if i==max(stages) else ""}><summary>第 {i} 步　·　{len(es)} 局</summary><section>'
  for e in es:
   if e['video']:
    marks=' '.join('<b>✓</b>' if x['success'] else '<span style="color:#ffab76">×</span>' for x in es if x['task']==e['task'])
    h+=f"""<article><video controls muted playsinline preload="metadata" src="{i}/videos/{e['video']}"></video>{marks}　{e['instruction']}<br><small>{e['suite']} · 初态 0 用时 {e['motion_steps']} 步</small></article>"""
  h+='</section></details>'
 (r/'tmp.html').write_text(h,encoding='utf8');(r/'tmp.html').replace(r/'index.html')
 return n
if __name__ == "__main__":
 build()
