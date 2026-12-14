"""Assemble disjoint manual native-book batches for the existing frozen NBA evaluator."""
import argparse
import csv
import gzip
import io
from pathlib import Path

from nba_period_ablation import allowed, policy_code
from nba_period_compare import read
from study_sources import digest, record, save


def unique(rows, key, description):
    indexed = {}
    for row in rows:
        value = key(row)
        if value in indexed:
            raise ValueError(f'Duplicate {description}: {value}')
        indexed[value] = row
    return indexed


def merge(batches, out, design_path, protocol_path, lock_path):
    design, lock = read(design_path),read(lock_path)
    if (not lock['selection']['ready_to_freeze']
            or lock['design_sha256']!=digest(design_path.read_bytes())
            or lock['protocol_sha256']!=digest(protocol_path.read_bytes())
            or lock['policy_code_sha256']!=policy_code()):
        raise ValueError('Frozen holdout policy does not match')
    exams, schedules, markets, boundaries, odds, priors = [],[],[],[],[],[]
    native_sources, source_books, summaries, event_files = {},{}, {},{}
    receipts=[]
    for batch in batches:
        finals = read(batch/'independent-finals.json')['games']
        ids = set(unique(finals,lambda g:g['game_id'],'game in batch'))
        if (any(not allowed(g['date'],design) for g in finals)
                or ids.intersection(lock['development_ids'])):
            raise ValueError('A batch contains excluded or development games')
        exams.extend(finals)
        rows = read(batch/'schedule/games.json')['games']
        schedules.extend(rows)
        events = read(batch/'events/manifest.json')
        markets.extend(events)
        period = read(batch/'boundaries.json')['rows']
        boundaries.extend(period)
        quotes = read(batch/'pregame-quotes.json')
        odds.extend(quotes)
        with gzip.open(batch/'prior.csv.gz','rt',newline='') as handle:
            batch_priors = list(csv.DictReader(handle))
        priors.extend(batch_priors)
        for group in (rows,events,period,quotes,batch_priors):
            if any(r['game_id'] not in ids for r in group):
                raise ValueError('Input receipt contains a game from outside its batch')
        if {r['game_id'] for r in period}!=ids:
            raise ValueError('Period audit differs from batch finals')
        source_summaries = batch/'summaries'
        for r in period:
            if 'checkpoints' in r:
                summaries[r['game_id']]=source_summaries/f"{r['game_id']}.json"
        for r in events:
            if 'error' not in r:
                event_files[r['game_id']]=batch/'events'/f"{r['game_id']}.json"

        books = read(batch/'books/receipt.json')
        if books['candidate_games']!=len(ids):
            raise ValueError('Book receipt count differs from batch finals')
        for hour in books['hours']:
            part = batch/'books/hours'/f"{hour['hour']}.json"
            data = read(part)
            if data['summary']!=hour:
                raise ValueError('Native book summary differs from its acquisition receipt')
            shards = {e['name']:e['sha256'] for e in hour['evidence']}
            for name,sha in shards.items():
                if native_sources.setdefault(name,sha)!=sha:
                    raise ValueError('Conflicting generation of a native archive shard')
            for row in data['rows']:
                if (row['game_id'] not in ids or row['file'] not in shards
                        or row.get('mirrored') or 'post_arrival' in row):
                    raise ValueError('Out-of-scope or reconstructed book in a native batch')
                key = row['file'],row['ordinal'],row['period']
                if key in source_books:
                    raise ValueError('Duplicate native book row at the same boundary')
                source_books[key]=row
        receipts.append(dict(first_date=min(g['date'] for g in finals),last_date=max(g['date'] for g in finals),
                             games=len(ids),finals_sha256=digest((batch/'independent-finals.json').read_bytes()),
                             books_sha256=digest((batch/'books/receipt.json').read_bytes())))
    unique(exams,lambda g:g['game_id'],'game across batches')
    unique(schedules,lambda g:g['game_id'],'schedule game')
    unique(priors,lambda g:g['game_id'],'pregame Elo prior')
    if not exams or not priors:
        raise ValueError('No registered holdout games or priors')
    out.mkdir(parents=True,exist_ok=False)
    record(out/'independent-finals.json',dict(games=sorted(exams,key=lambda g:(g['date'],g['game_id']))))
    record(out/'schedule/games.json',dict(games=schedules))
    record(out/'events/manifest.json',markets)
    record(out/'boundaries.json',dict(rows=sorted(boundaries,key=lambda r:r['game_id'])))
    record(out/'pregame-quotes.json',odds)
    record(out/'hours/native-books.json',dict(rows=list(source_books.values())))
    (out/'summaries').mkdir()
    for name, files in (('events',event_files),('summaries',summaries)):
        for gid, source in files.items():
            (out/name/f'{gid}.json').symlink_to(source.resolve(strict=True))
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(priors[0]))
    writer.writeheader()
    writer.writerows(priors)
    save(out/'prior.csv.gz',gzip.compress(buffer.getvalue().encode(),mtime=0))
    record(out/'merge-receipt.json',dict(candidate_games=len(exams),batches=receipts,
                                       source_shards=len(native_sources),native_book_rows=len(source_books),
                                       frozen_policy_sha256=digest(lock_path.read_bytes())))
    print(f'Merged {len(exams)} independent candidates from {len(batches)} native-book batches')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('design','protocol','lock','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('batches',type=Path,nargs='+')
    args=parser.parse_args()
    merge(args.batches,args.output,args.design,args.protocol,args.lock)
