import os, sys, shutil, subprocess, time, signal
from pathlib import Path

script = sys.argv[1]
peak = 0
with open(script+'.log','a',buffering=1) as log:
    p = subprocess.Popen([sys.executable,'-Bu',*sys.argv[1:]],stdout=log,stderr=log,start_new_session=True)
    print('PID',p.pid,file=log)
    while p.poll() is None:
        todo = [p.pid]
        rss = 0
        for pid in todo:
            try:
                rss += int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                for f in Path(f'/proc/{pid}/task').glob('*/children'):
                    todo.extend(map(int,f.read_text().split()))
            except (FileNotFoundError,ProcessLookupError):
                pass
        peak = max(peak,rss)
        if peak >= 15_800_000_000 or shutil.disk_usage('.').free < 41*2**30:
            os.killpg(p.pid,signal.SIGTERM)
            print('resource stop',file=log)
            break
        time.sleep(.05)
    print('exit',p.wait(),'peak bytes',peak,file=log)
