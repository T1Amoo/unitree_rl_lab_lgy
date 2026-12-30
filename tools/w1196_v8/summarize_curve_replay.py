"""Summarize the frozen-parameter envelope A/B replay without selecting new parameters."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from curve_spec import bounds

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
a=p.parse_args()
d=json.loads((a.input/'comparison.json').read_text())
data=np.load(a.input/'trajectories.npz')
rows=[]
for role,metrics in d['by_role'].items():
    for joint,old,new in zip(metrics['joints'],metrics['old_rmse_deg'],metrics['new_rmse_deg']):
        clips=[r for r in d['records'] if r['entry']['joint']==joint and r['entry']['dataset_role']==role]
        rows.append(dict(joint=joint,role=role,old_rmse_deg=old,new_rmse_deg=new,
            change_deg=new-old,change_percent=100*(new/old-1),
            max_clip_prediction_difference_deg=max(np.degrees(r['curve_prediction_difference_rmse_rad']) for r in clips),
            old_max_clip_saturation_percent=100*max(r['old_saturation_fraction'] for r in clips),
            new_max_clip_saturation_percent=100*max(r['new_saturation_fraction'] for r in clips)))
with (a.input/'per_joint.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
for ax,role in zip(axes[0],('fit','validation')):
    rs=[r for r in rows if r['role']==role];x=np.arange(len(rs))
    ax.bar(x-.2,[r['old_rmse_deg'] for r in rs],.4,label='Old envelope, frozen PACE')
    ax.bar(x+.2,[r['new_rmse_deg'] for r in rs],.4,label='Dyno candidate, same PACE')
    ax.set_xticks(x,[r['joint'] for r in rs]);ax.set_ylabel('Sim minus real RMSE [deg]')
    ax.set_title('Groups 1-6' if role=='fit' else 'Independent group 7');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
for ax,group in zip(axes[1],('large','small')):
    s=d['candidate_envelope']['groups'][group];old={**s,'saturation_effort':s['previous_saturation_effort']}
    speed=np.linspace(0,s['velocity_limit'],200)
    ax.plot(speed,[bounds(old,v)[1] for v in speed],label='Old positive-driving limit')
    ax.plot(speed,[bounds(s,v)[1] for v in speed],label='Candidate positive-driving limit')
    ratio=4.8 if group=='large' else 1.
    for i,point in enumerate(d['candidate_envelope']['source_points']):
        ax.scatter(point['omega_rad_s']/ratio,point['torque_Nm']*ratio,s=30,
                   label=('Gear-ratio estimates' if group=='large' else 'Dyno running points') if i==0 else None)
    ax.set_title(group+' motor; high-speed line is an assumption');ax.set_xlabel('Speed [rad/s]');ax.set_ylabel('Torque [Nm]')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(a.input/'curve_change_summary.png',dpi=160);fig.savefig(a.input/'curve_change_summary.pdf');plt.close(fig)

order=d['by_role']['fit']['joints']
# Select plots for explanation only; no fitted parameter is changed or chosen.
holdout=[(i,r) for i,r in enumerate(d['records']) if r['entry']['dataset_role']=='validation']
holdout.sort(key=lambda x:x[1]['curve_prediction_difference_rmse_rad'],reverse=True)
(a.input/'plots').mkdir(exist_ok=True)
for i,r in holdout[:4]:
    e=r['entry'];j=order.index(e['joint']);n=int(data['lengths'][i]);t=np.arange(n)*.005
    q=data['measured'][i,:n,j];cmd=data['target'][i,:n,j];sim=data['predicted'][i,:,:n]
    moving=np.flatnonzero(np.abs(np.gradient(cmd,.005))>1e-3)
    end=t[moving[-1]] if len(moving) else t[-1]
    masks=[np.ones(n,bool),(t>=max(0,end-10))&(t<=end)]
    fig,axes=plt.subplots(3,2,figsize=(14,9),sharex='col',layout='constrained')
    for column,mask in enumerate(masks):
        for y,label in [(cmd,'Recorded command'),(q,'Real encoder'),(sim[0],'Old curve'),(sim[1],'Candidate curve')]:
            axes[0,column].plot(t[mask],np.degrees(y[mask]),label=label,lw=.9)
        for k,label in enumerate(['Old curve - real','Candidate curve - real']):
            axes[1,column].plot(t[mask],np.degrees((sim[k]-q)[mask]),label=label,lw=.9)
            axes[2,column].plot(t[mask],data['applied_effort'][i,k,:n][mask],label=label.split(' - ')[0]+' applied torque',lw=.7)
        axes[0,column].set_title('Full clip' if column==0 else 'Last 10 s of excitation')
        for row in range(3):axes[row,column].grid(alpha=.2);axes[row,column].legend(fontsize=7)
        axes[2,column].set_xlabel('Time [s]')
    axes[0,0].set_ylabel('Position [deg]');axes[1,0].set_ylabel('Residual [deg]');axes[2,0].set_ylabel('Simulated torque [Nm]')
    fig.suptitle(e['joint']+' '+e['name']+' | identical PACE parameters; fixed-base approximation')
    fig.savefig(a.input/'plots'/f"{e['joint']}_{e['name']}.png",dpi=150);plt.close(fig)

lines=['V8 候选力矩曲线：固定 PACE 参数回放检查','',
       '仅修改 saturation_effort 形成恒力矩平台；PD、力矩硬上限、速度端点、惯量、摩擦和命令延迟均保持不变。',
       '没有进行重新拟合，没有用第七组选择曲线或参数，没有改变训练/实机程序。',
       '候选平台由测功运行点及4.8倍齿比估算约束；高速衰减与反向对称是假设，不能当作实测完整包络。',
       '所有12关节统一使用最新合并参数；包含223段拟合记录和46段第七组记录。',
       'L1-L4、R6保持原有新/旧来源各50%权重；其余7关节只用此次桌面新采集数据。',
       '机身固定、初始方向与对侧支撑姿态映射与此前辨识一致；未模拟手扶受力及晃动。','']
for role in ['fit','validation']:
    lines += [('第1-6组' if role=='fit' else '独立第7组')+'：仿真相对实测位置RMSE，单位度',
              '关节\t旧曲线\t候选曲线\t变化(%)\t单段最大新旧预测差(度)']
    for r in rows:
        if r['role']==role:lines.append(f"{r['joint']}\t{r['old_rmse_deg']:.6f}\t{r['new_rmse_deg']:.6f}\t{r['change_percent']:+.2f}\t{r['max_clip_prediction_difference_deg']:.6f}")
    lines.append('')
(a.input/'曲线变更检查.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows,ensure_ascii=False,indent=2))
