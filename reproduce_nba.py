"""One-command offline reproduction on an immutable acquisition directory."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path

from study_sources import digest,record

ROOT=Path(__file__).resolve().parent


def clock():
    return datetime.now(timezone.utc).isoformat()


def reproduce(data,out,books_python):
    steps=[]
    def run(name,exe,script,*args):
        cmd=[str(exe),str(ROOT/script),*map(str,args)]
        started=clock()
        print(name,flush=True)
        with (out/(name+'.log')).open('x') as handle:
            status=subprocess.run(cmd,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,MPLCONFIGDIR=str(out/'mpl-cache'))).returncode
        # Store relative commands wherever possible, making copied run trees understandable.
        portable=[os.path.relpath(arg,ROOT) if os.path.isabs(arg) else arg for arg in cmd]
        steps.append(dict(step=name,command=portable,start=started,end=clock(),exit=status))
        if status:
            raise RuntimeError(f'{name} failed, see {name}.log')
    try:
        for name in ('development','replica'):
            run(name,sys.executable,'nba_study.py','develop','--data',data,'--out',out/name)
            run('test-'+name,sys.executable,'nba_study.py','evaluate','--data',data,'--out',out/('test-'+name),
                '--frozen',out/name)
        run('injury-study',sys.executable,'nba_injury_study.py','--data',data,'--out',out/'injury-study')
        run('clock',sys.executable,'nba_clock.py','train','--data',data,'--out',out/'clock')
        run('availability',sys.executable,'nba_availability.py','--data',data,'--snapshot',data/'observation','--out',out/'availability')
        run('snapshot',sys.executable,'nba_study.py','snapshot','--data',data,'--snapshot',data/'observation',
            '--frozen',out/'development','--out',out/'snapshot')
        run('market',books_python,'nba_paper.py','--data',data,'--predictions',out/'test-development/pregame.csv.gz','--out',out/'market')
        run('verification',sys.executable,'verify_study.py','--data',data,'--frozen',out/'development',
            '--repeat',out/'replica','--evaluation',out/'test-development','--test-repeat',out/'test-replica',
            '--paper',out/'market','--out',out/'verification.json')
    except Exception as exc:
        record(out/'receipt.json',dict(status='failed',error=str(exc),steps=steps))
        raise
    record(out/'receipt.json',dict(status='passed',steps=steps,verification_sha256=digest((out/'verification.json').read_bytes())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/study-20261127'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--books-python',type=Path,default=ROOT/'.venv-books/bin/python')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    reproduce(a.data.resolve(),a.out.resolve(),a.books_python.absolute())
