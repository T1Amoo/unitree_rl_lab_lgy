"""V3 admission retains instantaneous yaw; quality failure never idles training."""
import math


def cells(full=False):
    result=[]
    for mu in ([.4,.6,1.] if full else [.4,.6]):
        result.append(dict(name=f'forward05_mu{mu}',grade=0,profile='ridge',
            command=[.5,0.,0.],friction=mu))
    if full:
        for name,cmd in [('stand',[0.,0.,0.]),('forward03',[.3,0.,0.]),('backward',[-.3,0.,0.]),
                         ('left',[0.,.3,0.]),('right',[0.,-.3,0.]),('turn_left',[0.,0.,1.]),('turn_right',[0.,0.,-1.])]:
            result.append(dict(name=name,grade=0,profile='ridge',command=cmd,friction=.6))
        for grade in [5,10,15]:
            for profile in ['ridge','trough']:
                result.append(dict(name=f'{profile}{grade}',grade=grade,profile=profile,command=[.3,0.,0.],friction=.6))
    return result


def assess(report,cell,baseline=None):
    expected=(report.get('num_trials')==32 and len(report.get('trials',[]))==32
        and report.get('command')==cell['command'] and report.get('friction')==cell['friction']
        and report.get('grade_deg')==cell['grade'] and report.get('profile')==cell['profile'])
    required=['instant_yaw_tracking_rmse_rps','heading_error_range_deg','cycle_velocity_rmse_mps',
              'cycle_yaw_rmse_rps','tilt_rms_deg','tilt_p95_deg','contact_slip_mps','joint_rmse_deg']
    if not expected or any(not math.isfinite(t.get(k,float('nan'))) for t in report.get('trials',[]) for k in required):
        return dict(passed=False,reason='incomplete or nonfinite matched trial set')
    grade=cell['grade']
    limits=dict(instant_yaw_tracking_rmse_rps=.4 if grade==0 else .5,
        heading_error_range_deg=15. if grade==0 else 25.,
        cycle_velocity_rmse_mps=.16 if grade<10 else .22,
        cycle_yaw_rmse_rps=.25,tilt_rms_deg=8. if grade==0 else 12.,
        tilt_p95_deg=15. if grade==0 else 22.,contact_slip_mps=.12,joint_rmse_deg=8.)
    if grade==0:
        if baseline is None:return dict(passed=False,reason='missing frozen-flat reference')
        for field,floor in [('instant_yaw_tracking_rmse_rps',.15),('heading_error_range_deg',8.),('contact_slip_mps',.05)]:
            value=baseline.get(field,float('nan'))
            if not math.isfinite(value):return dict(passed=False,reason='nonfinite reference')
            limits[field]=min(limits[field],max(floor,1.2*value))
    qualified=sum(t['success'] and t.get('cycles',0)>=5 and all(t[k]<=v for k,v in limits.items()) for t in report['trials'])/32
    return dict(passed=qualified>=(.9 if grade==0 else .8 if grade<15 else .6),
                qualified_fraction=qualified,limits=limits,
                scope='simulation only; no automatic hardware deployment')
