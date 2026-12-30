"""Recording quality and repeatability only; no simulated candidate or fit selection."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196_pace'))
from dataset import convert
from coverage_campaign import Wave
from compare_paired_hips import response

p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path)
a=p.parse_args();seq=json.loads((a.raw/'sequence.json').read_text())
results=[];errors=[];data=[]
for item in seq['groups']:
    name=item['directory']
    try:
        d=convert(a.raw/name,allow_base_motion=True);wave=Wave(**item['spec']['wave'])
        r=response(d,'R1',wave)
        result=dict(name=name,frequency_hz=wave.f0,amplitude_rad=wave.amplitude,
                    tracking_rmse_deg=math.degrees(r['tracking_rmse_rad']),
                    gain=r['frequency_response'][0]['amplitude_gain'],
                    phase_equivalent_ms=r['frequency_response'][0]['phase_delay_ms'],
                    gyro_rms_rad_s=r['gyro_rms_rad_s'],gyro_peak_rad_s=r['gyro_peak_rad_s'],
                    base_rotation_deg=math.degrees(d['quality']['max_base_rotation_rad']),
                    rotor_max_c=d['quality']['motor_max_rotor_c'],mos_max_c=d['quality']['motor_max_mos_c'],
                    measured_p99_speed_rad_s=r['measured_p99_speed_rad_s'],
                    quality=d['quality'],wave=vars(wave),model_predictions_used=False)
        results.append(result);data.append(d)
    except (ValueError,KeyError,OSError) as exc:
        errors.append(dict(name=name,error=str(exc)))
pairs=[]
for f in (2.,2.3,3.,4.):
    rows=[r for r in results if r['frequency_hz']==f]
    if len(rows)==2:
        x,y=rows
        pairs.append(dict(frequency_hz=f,names=[x['name'],y['name']],
            gain_difference_absolute=abs(y['gain']-x['gain']),
            gain_difference_percent=100*abs(y['gain']/x['gain']-1),
            phase_difference_ms=abs(y['phase_equivalent_ms']-x['phase_equivalent_ms']),
            tracking_rmse_change_percent=100*(y['tracking_rmse_deg']/x['tracking_rmse_deg']-1),
            gyro_rms=[x['gyro_rms_rad_s'],y['gyro_rms_rad_s']],
            base_rotation_deg=[x['base_rotation_deg'],y['base_rotation_deg']]))
result=dict(raw=str(a.raw),sequence_complete=seq['status']=='complete',records=results,errors=errors,pairs=pairs,
            purpose='Acquisition repeatability review only; no model predictions and no optimization',
            caveat='Equivalent phase lag includes closed-loop dynamics; it is not the PACE command delay.')
if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
