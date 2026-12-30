"""Observe the launched V11; stop only a verified process with sustained total collapse."""
import argparse,json,os,re,signal,time
from pathlib import Path


def parse(text):
    rows=[]
    for b in text.split('Learning iteration ')[1:]:
        n=re.match(r'(\d+)/',b)
        if not n:continue
        d={'iteration':int(n[1])}
        for key in ['Mean episode length','Mean reward','Episode_Termination/time_out',
                    'Episode_Termination/bad_orientation','Curriculum/terrain_levels']:
            m=re.search(re.escape(key)+r':\s*([-\d.]+)',b)
            if m:d[key]=float(m[1])
        if 'Episode_Termination/bad_orientation' in d:rows.append(d)
    return rows


def collapsed(rows,first_iteration):
    mature=[r for r in rows if r['iteration']>=first_iteration+500]
    recent=mature[-100:]
    return (len(recent)==100 and recent[-1]['iteration']-recent[0]['iteration']==99
            and all(r['Mean episode length']<100 and r['Episode_Termination/time_out']<.05
                    and r['Episode_Termination/bad_orientation']>.95 for r in recent))


def alive(receipt):
    p=Path('/proc')/str(receipt['pid'])
    try:
        stat=(p/'stat').read_text().rsplit(') ',1)[1].split()
        return (stat[0]!='Z' and stat[19]==receipt['start_ticks']
                and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==receipt['boot_id']
                and [x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]==receipt['argv'])
    except (OSError,IndexError):return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path,required=True);a=parser.parse_args()
    receipt=json.loads((a.report/'launch.json').read_text());log=a.report/'training.log'
    while alive(receipt):
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-1500000));rows=parse(f.read().decode(errors='replace'))
        if rows:
            bad=collapsed(rows,receipt['first_iteration'])
            state=dict(status='collapse_stop_requested' if bad else 'training',latest=rows[-1],
                updated_epoch=time.time(),guard='after 500 new updates: 100 consecutive updates, episode<2s, timeout<5%, orientation>95%')
            (a.report/'monitor_status.json').write_text(json.dumps(state,indent=2)+'\n')
            if bad and alive(receipt):
                os.kill(receipt['pid'],signal.SIGINT)
                return
        time.sleep(30)
    (a.report/'monitor_exit.json').write_text(json.dumps(dict(status='training_process_exited',time=time.time()),indent=2)+'\n')


if __name__=='__main__':main()
