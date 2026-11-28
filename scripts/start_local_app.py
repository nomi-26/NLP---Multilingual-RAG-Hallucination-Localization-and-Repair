"""Start/restart only this workspace's app in a hidden background process."""
from pathlib import Path
import subprocess
import sys
import psutil
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    for process in psutil.process_iter(['pid','name','cmdline','cwd']):
        try:
            command=process.info['cmdline'] or []
            if process.info['cwd'] and Path(process.info['cwd']).resolve()==ROOT and any(Path(a).name=='app.py' for a in command[1:]):
                process.terminate()
                try:process.wait(10)
                except psutil.TimeoutExpired:process.kill()
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if '--stop' in sys.argv:
        print('Stopped this workspace app.');raise SystemExit(0)
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    with (logs/'server.out.log').open('w') as out,(logs/'server.err.log').open('w') as err:
        process=subprocess.Popen([sys.executable,str(ROOT/'app.py')],cwd=ROOT,stdout=out,stderr=err,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (logs/'server.pid').write_text(str(process.pid))
    print('Server process',process.pid)
