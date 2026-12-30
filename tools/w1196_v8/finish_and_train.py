"""Select a frozen R1 fit by internal CV, replay holdouts, then start authorized V8."""
import datetime,hashlib,json,math,os,shutil,subprocess,sys,tarfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];REPORT=ROOT/'reports/w1196_v8_20261109'
CONTROL=REPORT/'v8_pipeline';CONTROL.mkdir(parents=True,exist_ok=False)
state=dict(status='waiting',phase='weighted_R1_fitting',supervisor_pid=os.getpid(),
    supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_epoch=time.time(),
    target_iterations=100000,num_envs=4096,save_interval=100,seed=42,
    initialization='random',loaded_checkpoint=None,symmetry_data_augmentation=True,symmetry_mirror_loss=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def save():state['updated_epoch']=time.time();write(CONTROL/'status.json',state)
environment={**os.environ,'OMNI_KIT_ACCEPT_EULA':'YES','ACCEPT_EULA':'Y','PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
def execute(phase,argv,output):
    log=CONTROL/(phase+'.log');state.update(status='running',phase=phase,argv=argv,output=str(output),log=str(log));save()
    with log.open('x') as stream:
        child=subprocess.Popen(argv,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        state.update(pid=child.pid,process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]);save()
        while child.poll() is None:
            if phase=='training_v8':
                checkpoints=list(output.glob('model_*.pt'))
                if checkpoints:
                    latest=max(checkpoints,key=lambda p:int(p.stem.split('_')[-1]))
                    state.update(latest_checkpoint=str(latest),latest_checkpoint_iteration=int(latest.stem.split('_')[-1]))
            save();time.sleep(5)
    assert child.returncode==0 and (output/'completed.json').exists() and not (output/'failure.json').exists(),(phase,child.returncode,str(log))

try:
    save()
    fit_status=REPORT/'r1_weighted_cv/control/status.json'
    while True:
        fit=json.loads(fit_status.read_text())
        if fit['status']=='failed':raise RuntimeError(fit.get('error','weighted R1 fit failed'))
        state['fitting_progress']=fit.get('progress');save()
        if fit['status']=='complete_review_required':break
        time.sleep(5)
    fitdir=REPORT/'r1_weighted_cv/fitting'
    result=json.loads((fitdir/'completed.json').read_text());assert result['completed'] and not result['holdout_trajectories_opened']
    cv=json.loads((fitdir/'weighted_cv.json').read_text());assert not cv['final_holdouts_opened']
    cv3=cv['bounds']['3']['weighted_cv_rmse_deg'];cv6=cv['bounds']['6']['weighted_cv_rmse_deg']
    # Predeclared small-tie rule prefers the narrower previously used bound.
    bound=6 if cv6<cv3*.98 else 3
    variant=result['variants'][f'visc{bound}'];source=Path(variant['path']);assert sha(source)==variant['sha256']
    final=REPORT/'final_parameters';final.mkdir(exist_ok=False)
    parameters=final/'pace_parameters.json';shutil.copy2(source,parameters)
    selection=dict(parameters_sha256=sha(parameters),chosen_viscous_upper=bound,
        r1_selection=dict(rule='Lowest frequency CV error on fitting records; prefer bound 3 within a 2 percent tie',
            cv3_deg=cv3,cv6_deg=cv6,weighted_cv_sha256=sha(fitdir/'weighted_cv.json'),
            latest_two_2hz_share=.7,low_motion_window_multiplier=4.,
            second_repeat_retained_prefix_seconds=16.5,all_other_valid_fitting_records_retained=True),
        parameters_selected_before_final_holdout=True,holdout_used_for_parameter_selection=False,
        training_scope='v7_with_new_pace_curve_and_parameters_restore_both_symmetry_options',
        limitations=['Fixed-base fitting cannot identify arbitrary support forces or body motion.',
            'Low-motion windows are relatively quieter; they are not fully fixed-base measurements.',
            'Dyno supports the plateau anchor; high-speed falloff and ratio efficiency remain assumptions.',
            'Identification validation does not establish real walking acceptance.'])
    write(final/'selection_before_validation.json',selection)
    validation=REPORT/'final_validation'
    execute('final_holdout_replay',[sys.executable,'-u',str(ROOT/'tools/w1196_v8/replay_final.py'),
        '--output',str(validation),'--parameters',str(parameters),
        '--supplement-manifest',str(REPORT/'r1_weighted_dataset_visc6/manifest.json'),'--headless','--device','cuda:0'],validation)
    valid=json.loads((validation/'validation.json').read_text());assert valid['parameters_sha256']==sha(parameters)
    assert valid['replay_complete'] and not valid['holdout_used_for_parameter_selection']
    # Training admission is an offline experiment gate, separate from strict no-regression and hardware acceptance.
    vals=valid['final_rmse_deg'];r1=valid['joint_order'].index('R1')
    assert len(vals)==12 and all(math.isfinite(v) and v<3. for i,v in enumerate(vals) if i!=r1)
    assert math.isfinite(vals[r1]) and vals[r1]<5.
    new=valid['supplement_2p3_hz'];assert len(new)==2
    assert all(math.isfinite(x['new_rmse_rad']) and math.degrees(x['new_rmse_rad'])<3. for x in new)
    selection.update(accepted_for_training=True,validation_sha256=sha(validation/'validation.json'),
        strict_no_regression=valid['strict_no_regression'],final_rmse_deg=vals,
        admission='Finite intact replay, non-R1 below 3 degrees, pooled R1 below 5 degrees, each new independent 2.3 Hz below 3 degrees; offline V8 experiment only',
        walking_hardware_acceptance=False)
    selection_path=final/'final_selection.json';write(selection_path,selection)
    state.update(selected_parameters=str(parameters),selection=str(selection_path),r1_parameters=variant['parameters'],
                 selected_viscous_upper=bound,validation=str(validation/'validation.json'));save()
    sources=[]
    for directory in ['tools/w1196_v8','source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2',
        'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5',
        'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v6',
        'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v7',
        'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v8']:
        sources+=list((ROOT/directory).rglob('*.py'))
    sources += [parameters,selection_path,validation/'validation.json']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources};write(CONTROL/'source_sha256.json',hashes)
    with tarfile.open(CONTROL/'training_sources.tar.gz','x:gz') as tar:
        for relative in sorted(hashes):tar.add(ROOT/relative,arcname=relative)
    base=[sys.executable,'-u',str(ROOT/'tools/w1196_v8/train.py'),'--parameters',str(parameters),
        '--validation',str(validation/'validation.json'),'--selection',str(selection_path),'--headless','--device','cuda:0']
    smoke=REPORT/'training_smoke'
    execute('v8_training_smoke',base+['--num_envs','32','--max_iterations','2','--output',str(smoke)],smoke)
    alignment=json.loads((smoke/'alignment_verified.json').read_text())
    assert alignment['symmetry']['data_augmentation'] and alignment['symmetry']['mirror_loss']
    assert alignment['independent_delay_groups'] and alignment['rewards_equal_v2']
    assert alignment['static_friction_range']==[.1,1.3] and alignment['dynamic_friction_range']==[.1,1.3]
    assert all(sha(ROOT/p)==h for p,h in hashes.items())
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d_%H-%M-%S')
    run=ROOT/'logs/rsl_rl/w1196_v8_pace_dc'/f'{stamp}_v8_dyno_refit_symmetry_seed42'
    state.update(run=str(run),smoke_verified=True);save()
    execute('training_v8',base+['--num_envs','4096','--max_iterations','100000','--output',str(run)],run)
    state.update(status='complete',phase='training_complete',finished_epoch=time.time());save()
except BaseException:
    state.update(status='failed',error=traceback.format_exc());save();raise
