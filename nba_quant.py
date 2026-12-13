"""Manual entry point for NBA research, local execution and release checks."""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    'pregame-check': ('nba_pregame_check.py', 'Check an upcoming NBA fixture, contract and both books once'),
    'schedule': ('sdv_data.py', 'Refresh an independent public NBA schedule'),
    'pregame': ('nba_expanded_forecast.py', 'Freeze or fit a pregame model'),
    'results': ('nba_result_snapshot.py', 'Capture an independent ESPN finals receipt'),
    'live': ('nba_live_events.py', 'Manually capture or verify live NBA events'),
    'capture-watch': ('nba_capture_watch.py', 'Run one explicitly requested live capture'),
    'lineups': ('nba_three_layer_live.py', 'Freeze a game-specific player context'),
    'enroll': ('nba_advanced_period_live.py', 'Enroll a live fixture or aggregate settled forecasts'),
    'market': ('nba_portfolio_capture.py', 'Manually register, capture or assemble public books'),
    'polymates': ('nba_readonly.py', 'Take one read-only Polymates snapshot'),
    'event-replay': ('nba_event_execution.py', 'Reproduce the one-game execution acceptance'),
    'portfolio': ('nba_portfolio_forward.py', 'Replay a frozen local portfolio'),
    'research': ('reproduce_nba.py', 'Reproduce the full historical research run'),
    'verify': ('verify_nba_delivery.py', 'Verify published metrics and local execution receipts'),
}
PACKAGES = ('numpy','scipy','scikit-learn','pyarrow','lightgbm','xgboost','threadpoolctl','joblib','torch')


def doctor():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    spec = ROOT/'experiments/portfolio-forward/protocol.json'
    print(json.dumps(dict(python=sys.version.split()[0],packages=versions,
        portfolio_protocol_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
        network_requests=0,automatic_collection=False,orders_submitted=0),indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step',required=True)
    sub.add_parser('doctor',help='Check the local environment without accessing the network')
    for step,(_,description) in COMMANDS.items():
        sub.add_parser(step,help=description,add_help=False)
    args,forwarded = parser.parse_known_args(argv)
    if args.step=='doctor':
        if forwarded:
            parser.error('doctor does not take arguments')
        doctor()
        return 0
    script,_=COMMANDS[args.step]
    return subprocess.run([sys.executable,str(ROOT/script),*forwarded],check=False).returncode


if __name__=='__main__':
    raise SystemExit(main())
