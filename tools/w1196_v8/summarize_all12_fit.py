"""Report frozen all-joint parameters and holdout regressions without choosing parameters."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--report',type=Path,required=True)
a=p.parse_args();fit=a.report/'all12_refit';out=a.report/'all12_refit_review'
done=json.loads((fit/'completed.json').read_text())
params=json.loads((fit/'pace_parameters.json').read_text())
val=json.loads((fit/'validation.json').read_text())
fs=json.loads((fit/'fit_summary.json').read_text())
curve=json.loads((a.report/'curve_only_replay/comparison.json').read_text())
bounds=json.loads((fit/'bound_diagnostics.json').read_text())
sha=hashlib.sha256((fit/'pace_parameters.json').read_bytes()).hexdigest()
assert sha==done['parameters_sha256']==val['parameters_sha256']
assert not val['holdout_used_for_parameter_selection'] and len(val['joints'])==12
out.mkdir(exist_ok=True)
rows=[]
for i,j in enumerate(val['joints']):
    ci=curve['by_role']['validation']['joints'].index(j)
    old=curve['by_role']['validation']['old_rmse_deg'][ci]
    baseline=math.degrees(val['previous_rmse_rad'][i]);new=math.degrees(val['refitted_rmse_rad'][i])
    flags=[k for k,flag in zip(bounds['fields'],bounds['near_bounds'][i]) if flag]
    rows.append(dict(joint=j,old_curve_old_parameters_validation_deg=old,
        new_curve_old_parameters_validation_deg=baseline,new_curve_refitted_validation_deg=new,
        validation_change_vs_same_curve_percent=100*(new/baseline-1),
        validation_change_vs_original_curve_percent=100*(new/old-1),
        fit_before_deg=math.degrees(fs['previous_rmse_rad'][i]),fit_combined_after_deg=math.degrees(fs['combined_rmse_rad'][i]),
        **params['joints'][j],near_bounds=';'.join(flags)))
clips=[]
for r in val['records']:
    e=r['entry'];before=math.degrees(r['previous_rmse_rad']);after=math.degrees(r['refitted_rmse_rad'])
    clips.append(dict(joint=e['joint'],name=e['name'],origin=e['origin'],before_deg=before,after_deg=after,
                      change_deg=after-before,base_motion_admission=r['quality']['admission']))
for name,data in [('parameters_and_scores.csv',rows),('validation_clips.csv',clips)]:
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
summary=dict(parameters_sha256=sha,formal_validation_passed=val['passed'],
    scoring='Previous parameters and refitted parameters compared under identical candidate envelope; first column also includes original envelope as context.',
    holdout_used_for_parameter_selection=False,validation_seen_before_this_refit=True,
    validation_improved_joints=[r['joint'] for r in rows if r['new_curve_refitted_validation_deg']<r['new_curve_old_parameters_validation_deg']-1e-4],
    validation_regressed_joints=[r['joint'] for r in rows if r['new_curve_refitted_validation_deg']>r['new_curve_old_parameters_validation_deg']+1e-4],
    rows=rows,clips=clips,hardware_or_training_modified=False)
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(13,5),layout='constrained');x=np.arange(12)
for offset,key,label in [(-.25,'old_curve_old_parameters_validation_deg','Original curve + previous PACE'),
                        (0,'new_curve_old_parameters_validation_deg','Candidate curve + previous PACE'),
                        (.25,'new_curve_refitted_validation_deg','Candidate curve + refitted PACE')]:
    ax.bar(x+offset,[r[key] for r in rows],.25,label=label)
ax.set_xticks(x,[r['joint'] for r in rows]);ax.set_ylabel('Sim minus real position RMSE [deg]')
ax.set_title('All 12 joints: group 7 validation; no time shift or holdout parameter selection')
ax.grid(axis='y',alpha=.2);ax.legend();fig.savefig(out/'all12_validation.png',dpi=170);plt.close(fig)
lines=['V8 新曲线下12关节重新拟合结果','',
       '全部12关节均执行60轮搜索。数据来源与组权重保持不变；第七组未用于优化或参数选择。',
       '第七组此前用于曲线影响检查，此处为保留验证集复验，不是首次未见测试。',
       '以下为位置预测相对实测的RMSE，单位度；不是电机目标跟随误差。',
       '关节\t原曲线原参数\t新曲线原参数\t新曲线重新拟合\t同曲线变化(%)\t贴边参数']
for r in rows:
    lines.append(f"{r['joint']}\t{r['old_curve_old_parameters_validation_deg']:.6f}\t{r['new_curve_old_parameters_validation_deg']:.6f}\t{r['new_curve_refitted_validation_deg']:.6f}\t{r['validation_change_vs_same_curve_percent']:+.3f}\t{r['near_bounds'] or '无'}")
lines += ['',f"严格逐关节不退步判据 passed={val['passed']}；不能省略退步项。",'参数文件SHA256：'+sha,
          '完整参数：parameters_and_scores.csv；全部46段验证：validation_clips.csv。',
          '机身固定回放不能重现手扶受力与机身晃动；候选力矩平台受测功点约束，高速段仍为假设。']
(out/'拟合结果说明.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
