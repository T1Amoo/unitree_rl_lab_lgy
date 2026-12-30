"""Compare measured coverage and frozen official-PACE predictions on held-out clips."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from subset_fit_data import ROOT,NAMES,DT,load_records,digest,write
from coverage_campaign import Wave
from retest_data import weights


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a)))) if len(a) else None


def gain_phase(t,command,real,frequency):
    """Fundamental sine regression; no shifting/optimizing time alignment."""
    x=np.column_stack((np.sin(2*np.pi*frequency*t),np.cos(2*np.pi*frequency*t),np.ones(len(t))))
    a=np.linalg.lstsq(x,command,rcond=None)[0];b=np.linalg.lstsq(x,real,rcond=None)[0]
    phase=np.angle(np.exp(1j*(np.arctan2(a[1],a[0])-np.arctan2(b[1],b[0]))))
    return dict(amplitude_ratio=float(np.linalg.norm(b[:2])/np.linalg.norm(a[:2])),
                phase_lag_ms=float(phase/(2*np.pi*frequency)*1000))


def features(e,d):
    j=NAMES.index(e['joint']);q=d['dof_pos'][:,j].numpy();dq=d['dof_vel'][:,j].numpy();cmd=d['des_dof_pos'][:,j].numpy()
    result=dict(name=e.get('name',e.get('record')),origin=e['origin'],group=e['group'],samples=len(q),duration_s=len(q)*DT,
        measured_range_rad=[float(q.min()),float(q.max())],command_range_rad=[float(cmd.min()),float(cmd.max())],
        speed_abs_p99=float(np.quantile(abs(dq),.99)),speed_abs_max=float(abs(dq).max()),
        positive_4rad_s_s=float((dq>=4).sum()*DT),negative_4rad_s_s=float((dq<=-4).sum()*DT),
        positive_5rad_s_s=float((dq>=5).sum()*DT),negative_5rad_s_s=float((dq<=-5).sum()*DT),
        tracking_rmse_rad=rmse(cmd-q),fixed_base_screen=d['quality']['fixed_base_accepted'],
        max_rotation_rad=d['quality']['max_base_rotation_rad'],max_gyro_rad_s=d['quality']['max_base_gyro_rad_s'],
        quality=d['quality'])
    w=e.get('wave')
    if w and w['f0']==w['f1'] and len(w.get('harmonics',[1]))==1:
        t=d['time'].numpy();mask=(t>=w['before']+w['taper'])&(t<w['before']+w['duration']-w['taper'])
        result['steady_frequency_hz']=w['f0'];result.update(gain_phase(t[mask],cmd[mask],q[mask],w['f0']))
    return result


def coverage(records,joint):
    j=NAMES.index(joint);clips=[features(e,d) for e,d in records]
    q,dq,cmd=[np.concatenate([d[k][:,j].numpy() for _,d in records]) for k in ('dof_pos','dof_vel','des_dof_pos')]
    return dict(records=len(records),duration_s=len(q)*DT,measured_range_rad=[float(q.min()),float(q.max())],
        robust_measured_range_rad=np.quantile(q,[.001,.999]).tolist(),command_range_rad=[float(cmd.min()),float(cmd.max())],
        max_clip_speed_p99=max(c['speed_abs_p99'] for c in clips),speed_abs_max=float(abs(dq).max()),
        positive_4rad_s_s=float((dq>=4).sum()*DT),negative_4rad_s_s=float((dq<=-4).sum()*DT),
        positive_5rad_s_s=float((dq>=5).sum()*DT),negative_5rad_s_s=float((dq<=-5).sum()*DT),
        fixed_base_screen_records=sum(c['fixed_base_screen'] for c in clips),clips=clips)


def comparison_stats(previous,refitted,real,mask):
    before=rmse((previous-real)[mask]);after=rmse((refitted-real)[mask])
    return dict(samples=int(mask.sum()),previous_rmse_rad=before,refitted_rmse_rad=after,
                improvement_pct=(1-after/before)*100 if before else None)


def plot_record(path,e,d,previous,refitted,old_sat,new_sat):
    j=NAMES.index(e['joint']);t=d['time'].numpy();cmd=d['des_dof_pos'][:,j].numpy();real=d['dof_pos'][:,j].numpy()
    if e.get('wave'):
        w=Wave(**e['wave']);center=float(cmd[0]);planned=center+w.offset(t);end=w.before+w.duration
        planned_label='Planned target'
    else:
        planned=cmd;end=float(t[np.flatnonzero(abs(np.gradient(cmd,DT))>1e-3)[-1]])
        planned_label='Target = logged command (no separate plan trace)'
    zoom=(t>=max(0,end-10))&(t<=end)
    fig,axes=plt.subplots(3,2,figsize=(15,10),sharex='col',layout='constrained',gridspec_kw={'height_ratios':[3,2,1]})
    for col,mask in enumerate((np.ones(len(t),bool),zoom)):
        for y,label,color,ls in ((planned,planned_label,'#777777','--'),(cmd,'Published command','#d89000',':'),
            (real,'Real encoder','#222222','-'),(previous,'Previous PACE','#d55e00','-'),(refitted,'Refitted PACE','#0072b2','-')):
            axes[0,col].plot(t[mask],y[mask],label=label,color=color,ls=ls,lw=1)
        for y,label,color in ((previous,'Previous - real','#d55e00'),(refitted,'Refitted - real','#0072b2')):
            axes[1,col].plot(t[mask],(y-real)[mask],label=label,color=color,lw=1)
        axes[1,col].axhline(0,color='#888888',lw=.7)
        axes[2,col].step(t[mask],np.ones(mask.sum()),where='post',label='Enabled: verified all samples',color='#009e73')
        axes[2,col].step(t[mask],old_sat[mask]*.7,where='post',label='Previous sim torque clipping (0 / .7)',color='#d55e00',lw=.7)
        axes[2,col].step(t[mask],new_sat[mask]*.4,where='post',label='Refitted sim torque clipping (0 / .4)',color='#0072b2',lw=.7)
        axes[0,col].set_title('Full recording' if col==0 else 'Last 10 seconds of active excitation')
        axes[2,col].set_xlabel('Time [s]')
        for ax in axes[:,col]:ax.grid(alpha=.2);ax.legend(fontsize=7,loc='upper right')
    axes[0,0].set_ylabel('Joint position [rad]');axes[1,0].set_ylabel('Prediction residual [rad]');axes[2,0].set_ylabel('Flags')
    fig.suptitle(f"{e['joint']} | {e['origin']} | {e['name']} | group 7 held out\nFixed-base replay; no time shift; hardware torque saturation is unmeasured")
    fig.savefig(path,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--fit',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);m=json.loads(a.manifest.read_text());order=m['joint_order'];rows=[]
    walks=json.loads((ROOT/'reports/w1196_pace_coverage_20261107/coverage.json').read_text())
    for joint in order:
        fit=load_records(a.manifest,joint,'fit');origins={o:coverage([(e,d) for e,d in fit if e['origin']==o],joint) for o in ('previous','coverage')}
        walking=next(r['walking'] for r in walks['joints'] if r['joint']==joint)
        required_lo=min(v['all_prefall']['q_p01_p99_rad'][0] for v in walking.values())
        required_hi=max(v['all_prefall']['q_p01_p99_rad'][1] for v in walking.values())
        required_speed=max(v['all_prefall']['speed_abs_p95_p99_max'][1] for v in walking.values())
        for origin,summary in origins.items():
            clips=[d for e,d in fit if e['origin']==origin];j=NAMES.index(joint);dq=np.concatenate([d['dof_vel'][:,j].numpy() for d in clips])
            lo,hi=summary['robust_measured_range_rad'];pos=float((dq>=required_speed).sum()*DT);neg=float((dq<=-required_speed).sum()*DT)
            summary['walking_comparison']=dict(required_q_p01_p99_rad=[required_lo,required_hi],required_abs_speed_p99=required_speed,
                q_covers_recorded_central_range=lo<=required_lo and hi>=required_hi,
                positive_seconds_at_required_speed=pos,negative_seconds_at_required_speed=neg,
                both_directions_at_least_1s=pos>=1 and neg>=1)
        rows.append(dict(joint=joint,fit_coverage=origins))
    coverage_result=dict(joint_order=order,joints=rows,manifest_sha256=digest(a.manifest),
        pending_transfer_joints=m.get('pending_transfer_joints',[]),deferred_joints=m['deferred_joints'],
        scope='Measured marginal position/velocity coverage of fit groups 1..6. No loaded torque/ground-contact coverage claim.',
        hardware_or_training_modified=False)
    write(a.output/'coverage_comparison.json',coverage_result)
    x=np.arange(len(order));fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained')
    for dx,origin,label,color in ((-.18,'previous','Previous measured corpus','#888888'),(.18,'coverage','New measured corpus','#0072b2')):
        axes[0].bar(x+dx,[r['fit_coverage'][origin]['max_clip_speed_p99'] for r in rows],.34,label=label,color=color)
        for i,r in enumerate(rows):
            span=np.degrees(r['fit_coverage'][origin]['robust_measured_range_rad']);axes[1].plot([i+dx]*2,span,color=color,lw=5,label=label if i==0 else None)
    axes[0].plot(x,[r['fit_coverage']['coverage']['walking_comparison']['required_abs_speed_p99'] for r in rows],'kx',label='Recorded walking speed p99')
    for ax in axes:ax.set_xticks(x,order);ax.grid(axis='y',alpha=.2);ax.legend()
    axes[0].set_ylabel('Largest clip p99 measured |dq| [rad/s]');axes[1].set_ylabel('Measured q, p0.1..p99.9 [deg]')
    fig.suptitle('Fit groups 1..6: actual measured coverage, independent of parameter fitting')
    fig.savefig(a.output/'coverage_comparison.png',dpi=160);plt.close(fig)
    lines=['# PACE 补测数据与拟合对比','',f"本报告范围：{', '.join(order)}。未测的 R1–R5 留待下次。",
        f"已测但尚缺本地原始文件：{', '.join(m.get('pending_transfer_joints',[])) or '无'}。",'',
        '固定机身回放沿用实测 IMU 初始方向；对侧折腿按既有约定在仿真中还原默认姿态。手扶/桌面支撑的力没有测量，结果只能代表该辨识条件。',
        '','## 数据覆盖','', '|关节|原先速度 P99|补测速度 P99|补测正/反向 ≥4 rad/s 秒数|补测固定机身筛选通过|','|---|---:|---:|---:|---:|']
    for r in rows:
        b,n=[r['fit_coverage'][o] for o in ('previous','coverage')]
        lines.append(f"|{r['joint']}|{b['max_clip_speed_p99']:.2f}|{n['max_clip_speed_p99']:.2f}|{n['positive_4rad_s_s']:.2f} / {n['negative_4rad_s_s']:.2f}|{n['fixed_base_screen_records']}/{n['records']}|")
    lines+=['','速度单位 rad/s；P99 是各记录实测速度绝对值第 99 百分位的最大值，不是目标速度。第七组没有计入上述拟合覆盖。',
        '固定机身筛选阈值为姿态变化 0.12 rad、角速度 0.25 rad/s；超限记录按既有要求保留并标注，不能因此宣称固定基座模型已准确。',
        '','![覆盖比较](coverage_comparison.png)']
    lines+=['','## 实测幅值响应','',
        '下表取本次第五组的稳定正弦段，按已发布命令计算基频幅值比。不同频率的测试幅度不同；这些数字描述本次测量，不能当作硬件改善幅度。',
        '', '|关节|1.67 Hz 幅值比|3 Hz 幅值比|4 Hz 幅值比|4 Hz 相位折算滞后 (ms)|','|---|---:|---:|---:|---:|']
    for r in rows:
        clips={c['name']:c for c in r['fit_coverage']['coverage']['clips']}
        cs=[clips[f'05_frequency_{i}'] for i in (1,2,3)]
        lines.append(f"|{r['joint']}|{cs[0]['amplitude_ratio']:.3f}|{cs[1]['amplitude_ratio']:.3f}|{cs[2]['amplitude_ratio']:.3f}|{cs[2]['phase_lag_ms']:.1f}|")
    lines+=['','幅值比 >1 表示超调/共振放大；<1 表示基频幅值衰减。相位折算滞后包括机械与闭环动态，不能直接视为命令传输延迟。',
        '','## 与已有实机行走范围比较','', '|关节|补测角度覆盖步行 P01–P99|正/反向达到步行速度 P99 的时间 (s)|','|---|---|---:|']
    for r in rows:
        c=r['fit_coverage']['coverage']['walking_comparison']
        lines.append(f"|{r['joint']}|{'是' if c['q_covers_recorded_central_range'] else '否'}|{c['positive_seconds_at_required_speed']:.2f} / {c['negative_seconds_at_required_speed']:.2f}|")
    lines+=['','参考范围取已有 V6/同事实机记录的摔倒前片段，并取两者较宽范围；仅比较角度、速度的各自分布，不代表负载、角度与速度组合、接触工况已覆盖。']
    if a.fit is None:
        lines+=['','## 拟合状态','','尚无新参数的验证结果。本文件仅报告数据覆盖，不能据此声称拟合或实机跟随已改善。']
        (a.output/'README.md').write_text('\n'.join(lines)+'\n');print(json.dumps(coverage_result,ensure_ascii=False)[:300]);return
    done=json.loads((a.fit/'completed.json').read_text());assert done['fit_completed']
    validation=json.loads((a.fit/'validation.json').read_text());assert validation['joints']==order
    params=json.loads((a.fit/'pace_parameters.json').read_text());assert done['parameters_sha256']==digest(a.fit/'pace_parameters.json')==validation['parameters_sha256']
    npz=np.load(a.fit/'validation_trajectories.npz');heldout=[item for joint in order for item in load_records(a.manifest,joint,'validation')]
    assert len(heldout)==len(validation['records'])==len(npz['lengths'])
    clip_rows=[];(a.output/'plots').mkdir(exist_ok=True)
    for i,((e,d),result) in enumerate(zip(heldout,validation['records'])):
        assert e==result['entry'];n=len(d['time']);assert n==npz['lengths'][i];j=NAMES.index(e['joint'])
        real=d['dof_pos'][:,j].numpy();cmd=d['des_dof_pos'][:,j].numpy();dq=d['dof_vel'][:,j].numpy()
        previous=npz['previous'][i,:n];refitted=npz['refitted'][i,:n]
        assert np.allclose(npz['measured'][i,:n,j],real) and np.allclose(npz['target'][i,:n,j],cmd)
        overall=comparison_stats(previous,refitted,real,np.ones(n,bool))
        assert np.isclose(overall['previous_rmse_rad'],result['previous_rmse_rad'],rtol=1e-4,atol=1e-7)
        assert np.isclose(overall['refitted_rmse_rad'],result['refitted_rmse_rad'],rtol=1e-4,atol=1e-7)
        bins={}
        for lo,hi in ((0,1),(1,2),(2,3),(3,4),(4,5),(5,float('inf'))):
            bins[f'{lo}..{hi}rad_s']=comparison_stats(previous,refitted,real,(abs(dq)>=lo)&(abs(dq)<hi))
        plot=f"plots/{e['joint']}_{e['name']}.png"
        plot_record(a.output/plot,e,d,previous,refitted,npz['previous_saturated'][i,:n],npz['refitted_saturated'][i,:n])
        clip_rows.append(dict(joint=e['joint'],entry=e,overall=overall,speed_bins=bins,quality=d['quality'],plot=plot,
            previous_sim_clipped_fraction=float(npz['previous_saturated'][i,:n].mean()),
            refitted_sim_clipped_fraction=float(npz['refitted_saturated'][i,:n].mean())))
    joint_rows=[]
    for k,joint in enumerate(order):
        joint_clips=[r for r in clip_rows if r['joint']==joint];parts={}
        for origin in ('previous','coverage'):
            chosen=[r for r in joint_clips if r['entry']['origin']==origin]
            w=weights([r['entry'] for r in chosen]).numpy()
            before=float(np.sqrt(sum(ww*r['overall']['previous_rmse_rad']**2 for ww,r in zip(w,chosen))))
            after=float(np.sqrt(sum(ww*r['overall']['refitted_rmse_rad']**2 for ww,r in zip(w,chosen))))
            parts[origin]=dict(previous_rmse_rad=before,refitted_rmse_rad=after,improvement_pct=(1-after/before)*100)
        before,after=validation['previous_rmse_rad'][k],validation['refitted_rmse_rad'][k]
        joint_rows.append(dict(joint=joint,origins=parts,combined=dict(previous_rmse_rad=before,refitted_rmse_rad=after,improvement_pct=(1-after/before)*100),
            regressed_records=[r['entry']['name'] for r in joint_clips if r['overall']['improvement_pct']<0]))
    write(a.output/'model_comparison.json',dict(joints=joint_rows,records=clip_rows,parameters_sha256=done['parameters_sha256'],
        holdout_used_for_parameter_selection=False,hardware_or_training_modified=False))
    with (a.output/'heldout_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['joint','origin','record','previous_rmse_rad','refitted_rmse_rad','improvement_pct']);writer.writeheader()
        for r in clip_rows:writer.writerow(dict(joint=r['joint'],origin=r['entry']['origin'],record=r['entry']['name'],**{k:v for k,v in r['overall'].items() if k!='samples'}))
    lines+=['','## 独立第七组：同一条实测轨迹比较新旧参数','',
        '拟合使用第 1–6 组；新旧采集来源各占 50%，来源内各组等权、组内记录等权。参数冻结后才进行第七组回放验证，没有通过时间平移抵消延迟。',
        '官方 `pace-sim2real 0.2.0` 的 `PaceDCMotor`，命令侧延迟、5 ms 仿真步长；只拟合 armature、黏性摩擦、静/动摩擦和命令延迟。PD、力矩/速度曲线端点不变。',
        '', '|关节|旧第七组误差：原→新 (rad)|新第七组误差：原→新 (rad)|新第七组改善|','|---|---:|---:|---:|']
    for r in joint_rows:
        b,n=[r['origins'][o] for o in ('previous','coverage')]
        lines.append(f"|{r['joint']}|{b['previous_rmse_rad']:.4f} → {b['refitted_rmse_rad']:.4f}|{n['previous_rmse_rad']:.4f} → {n['refitted_rmse_rad']:.4f}|{n['improvement_pct']:+.1f}%|")
    lines+=['','改善为 RMSE 的相对下降；负数表示退步。与旧数据自身的历史分数不同，这里始终在同一条验证数据上比较两个模型。',
        '','## 误差仍然较大的记录','']
    for r in sorted(clip_rows,key=lambda x:x['overall']['refitted_rmse_rad'],reverse=True)[:10]:
        lines.append(f"- [{r['joint']} {r['entry']['name']}]({r['plot']})：{r['overall']['refitted_rmse_rad']:.4f} rad，变化 {r['overall']['improvement_pct']:+.1f}%。")
    lines+=['','## 使用范围','','这是执行器仿真模型改善的验证，不代表真实电机硬件变快，也不直接代表站立/行走策略已改善。桌面支撑/手扶受力和落脚负载没有标定，仍需后续实机行走验证。',
        'R1–R5 沿用旧参数；本轮没有开始新训练或部署。所有拟合参数、逐条指标、速度分箱误差和曲线随本报告保存。',
        '','参考：[PACE 官方基础教程](https://example.invalid/technical-reference/) 。']
    old_path=ROOT/'reports/w1196_pace_retest_20261106/official_retest_fit/pace_parameters.json'
    old=json.loads(old_path.read_text());assert digest(old_path)==params['previous_parameters_sha256']
    bounds=json.loads((a.fit/'bound_diagnostics.json').read_text())
    lines+=['','## 参数变化','', '|关节|armature 原→新|黏性摩擦 原→新|静/动摩擦 原→新|命令延迟步数 原→新|贴近边界|','|---|---:|---:|---:|---:|---|']
    parameter_rows=[]
    for k,joint in enumerate(order):
        b,n=old['joints'][joint],params['joints'][joint]
        flags=[field for field,flag in zip(bounds['fields'],bounds['near_bounds'][k]) if flag]
        parameter_rows.append(dict(joint=joint,previous=b,refitted=n,near_bounds=flags))
        values=[f"{b[f]:.5g} → {n[f]:.5g}" for f in bounds['fields']]
        lines.append('|'+ '|'.join([joint,*values,', '.join(flags) or '无'])+'|')
    write(a.output/'parameter_comparison.json',dict(joints=parameter_rows,untouched_joints=[j for j in NAMES if j not in order]))
    lines+=['','延迟每步 5 ms；贴近边界指距搜索区间端点不足 1%，不是置信区间。若摩擦/惯量参数贴边，应结合残差与支撑条件判断模型能力，不能直接当作电机真实物理参数。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    write(a.output/'completed.json',dict(passed=True,parameters_sha256=done['parameters_sha256'],manifest_sha256=digest(a.manifest),records=len(heldout)))
    print(json.dumps(joint_rows,indent=2))


if __name__=='__main__':main()
