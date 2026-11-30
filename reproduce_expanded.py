"""Offline replay from packaged, hash-pinned NBA research inputs and the per-game benchmark."""
import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from nba_walkforward_verify import verify
from study_sources import digest, record

ROOT=Path(__file__).resolve().parent
BUNDLE=ROOT/'experiments/2026-11-28-expanded'


def unpack(destination):
    package=json.loads((BUNDLE/'package.json').read_bytes())
    archive=BUNDLE/'pregame-inputs.tar.gz'
    if digest(archive.read_bytes())!=package['sha256']:
        raise ValueError('Research-data archive checksum mismatch')
    destination.mkdir(parents=True,exist_ok=False)
    with tarfile.open(archive,'r:gz') as tar:
        seen=set()
        for entry in tar:
            name=entry.name
            if not entry.isfile() or name not in package['files'] or Path(name).is_absolute() or '..' in Path(name).parts or name in seen:
                raise ValueError('Invalid package member: '+name)
            seen.add(name)
            raw=tar.extractfile(entry).read()
            if digest(raw)!=package['files'][name]:
                raise ValueError('File checksum mismatch: '+name)
            path=destination/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as handle:
                handle.write(raw)
        if seen!=set(package['files']):
            raise ValueError('Incomplete data package')


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    try:
        unpack(out/'inputs')
        subprocess.run([sys.executable,ROOT/'nba_walkforward.py','--data',out/'inputs','--out',out/'run'],check=True)
        receipt=verify(BUNDLE/'run',out/'run',BUNDLE/'protocol.json')
        subprocess.run([sys.executable,ROOT/'nba_report_ablation.py',BUNDLE/'injury-team-snapshots.json',
            out/'run/predictions-2026.csv.gz',out/'inputs/schedule/games.json',out/'injury-ablation.json'],check=True)
        new=json.loads((out/'injury-ablation.json').read_bytes())
        old=json.loads((BUNDLE/'injury-ablation.json').read_bytes())
        for field in ('protocol_sha256','fits','train_games','evaluation_games','date_ranges','rows'):
            if new[field]!=old[field]:
                raise ValueError('Injury ablation differs: '+field)
        record(out/'verification.json',dict(**receipt,injury_ablation_verified=True))
    except Exception as exc:
        record(out/'failure.json',dict(error=str(exc),type=type(exc).__name__))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
