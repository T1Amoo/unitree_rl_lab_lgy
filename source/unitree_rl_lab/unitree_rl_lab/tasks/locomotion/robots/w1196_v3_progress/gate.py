"""Validate an independent deterministic evaluation before allowing harder terrain."""
import math


def validate_gate(report, run_id, source_id, current_iteration, max_age=2000):
    try:
        iteration=int(report['iteration']);age=current_iteration-iteration
        fraction=float(report['stand_3s_pass_fraction'])
        if report['status']!='complete' or report['run_id']!=run_id or report['source_id']!=source_id:
            return 0.,-1.,False
        if not run_id or not source_id or report['action_sampling']!='deterministic' or report['observation_noise'] is not True:
            return 0.,-1.,False
        if not 0<=age<=max_age or not math.isfinite(fraction) or not 0<=fraction<=1:
            return 0.,float(age),False
        if report['standing_envs']<32 or report['duration_s']<10. or len(report['checkpoint_sha256'])!=64:
            return 0.,float(age),False
        int(report['checkpoint_sha256'],16)
        return fraction,float(age),True
    except (KeyError,TypeError,ValueError,OverflowError):return 0.,-1.,False
