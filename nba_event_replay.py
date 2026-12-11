"""Replay each historical play using only observable scoreboard and event fields."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from study_sources import digest, record

FIELDS = ('game_id', 'sequence_number', 'game_play_number', 'period_number', 'clock_display_value',
          'home_team_id', 'away_team_id', 'team_id', 'home_score', 'away_score',
          'type_text', 'shooting_play', 'scoring_play', 'athlete_id_1', 'athlete_id_2')
COUNTS = ('points', 'field_goal_attempts', 'field_goals_made', 'free_throw_attempts',
          'free_throws_made', 'fouls', 'offensive_rebounds', 'defensive_rebounds', 'steals', 'turnovers')


def possession_after(kind, side, shooting, scoring):
    """Infer the next offense only when the current event makes it plausible."""
    if side is None:
        return 0
    if 'offensive rebound' in kind or 'defensive rebound' in kind or kind == 'steal':
        return side
    if 'turnover' in kind:
        return -side
    if shooting and scoring and 'free throw' not in kind:
        return -side
    return 0


def replay(plays, starters=None, ratings=None, *, allow_score_corrections=False, recover_lineups=False, actor_evidence=False):
    """Yield prefix-only states, retaining scoring actions at the same clock in source order."""
    active = {team: set(players) for team, players in (starters or {}).items()}
    ratings = ratings or {}
    prior_score = opening = (0, 0)
    period, clock, previous_sequence = 0, 0, -1
    game = [Counter(), Counter()]
    quarter = [Counter(), Counter()]
    identity = None
    recent = []
    for play in plays:
        seq = play['sequence_number']
        q = play['period_number']
        teams = (play['home_team_id'], play['away_team_id'])
        ids = (play['game_id'], *teams)
        if identity is None:
            identity = ids
        if ids != identity or teams[0] == teams[1] or None in teams or seq <= previous_sequence:
            raise ValueError('Inconsistent event identity or sequence')
        if q != period:
            if period:
                active.clear()  # A fresh period can begin with unannounced lineup changes.
                if recover_lineups:
                    active.update((team,set()) for team in teams)
            if q != period + 1 or (period and clock != 0):
                raise ValueError('Missing period or period boundary')
            opening = prior_score
            quarter = [Counter(), Counter()]
            period, clock = q, 720 if q <= 4 else 300
        minutes, seconds = play['clock_display_value'].split(':')
        remaining = 60 * int(minutes) + float(seconds)
        score = (play['home_score'], play['away_score'])
        kind = (play['type_text'] or '').lower()
        adjusted_clock = remaining > clock and kind == 'substitution' and score == prior_score
        if adjusted_clock:
            remaining = clock
        if not math.isfinite(remaining) or not 0 <= remaining <= clock:
            raise ValueError('Invalid event clock')
        if any(type(s) is not int or s < start for s, start in zip(score, opening)):
            raise ValueError('Invalid score or correction to a closed period')
        correction = any(s < old for s, old in zip(score, prior_score))
        if correction and not allow_score_corrections:
            raise ValueError('Invalid or corrected score')
        delta = [Counter(points=s-old) for s, old in zip(score, prior_score)]
        team = play['team_id']
        if team in teams:
            stats = delta[teams.index(team)]
            if 'free throw' in kind and play['shooting_play']:
                stats['free_throw_attempts'] += 1
                stats['free_throws_made'] += int(bool(play['scoring_play']))
            elif play['shooting_play']:
                stats['field_goal_attempts'] += 1
                stats['field_goals_made'] += int(bool(play['scoring_play']))
            for label, key in (('offensive rebound', 'offensive_rebounds'),
                               ('defensive rebound', 'defensive_rebounds'), ('steal', 'steals'),
                               ('turnover', 'turnovers'), ('foul', 'fouls')):
                if label in kind:
                    stats[key] += 1
        for side in range(2):
            game[side].update(delta[side])
            quarter[side].update(delta[side])
        recent.append(dict(sequence=seq, clock=remaining, home=dict(delta[0]), away=dict(delta[1])))
        recent = recent[-20:]
        table = lambda values: [{k: side[k] for k in COUNTS} for side in values]
        side = (1 if team == teams[0] else -1) if team in teams else None
        possession = possession_after(kind, side, play['shooting_play'], play['scoring_play'])
        if recover_lineups and kind == 'substitution' and team in teams:
            lineup = active.setdefault(team,set())
            enter,leave=play.get('athlete_id_1'),play.get('athlete_id_2')
            if not enter or not leave or enter==leave or enter in lineup or (
                    len(lineup)==5 and leave not in lineup):
                lineup.clear()
            else:
                lineup.discard(leave)
                lineup.add(enter)
        elif active and kind == 'substitution':
            lineup = active.get(team, set())
            enter, leave = play.get('athlete_id_1'), play.get('athlete_id_2')
            if enter is None or leave not in lineup or enter in lineup or any(
                    enter in players for players in active.values()):
                active.clear()
            else:
                lineup.remove(leave)
                lineup.add(enter)
        if actor_evidence and team in teams and kind != 'substitution':
            actor=play.get('athlete_id_1')
            if actor and (play['shooting_play'] or kind in ('offensive rebound','defensive rebound')):
                own=active.setdefault(team,set())
                other=active.setdefault(teams[1-teams.index(team)],set())
                if actor in other:
                    other.clear()
                if len(own)==5 and actor not in own:
                    own.clear()
                own.add(actor)
        lineup_known = (all(len(active.get(key, ())) == 5 for key in teams)
                        and not active[teams[0]] & active[teams[1]])
        lineup_margin = (sum(ratings.get(pid, 0.) for pid in active[teams[0]]) -
                         sum(ratings.get(pid, 0.) for pid in active[teams[1]])) if lineup_known else 0.
        lineup = tuple(tuple(sorted(active[key])) for key in teams) if lineup_known else None
        yield dict(on_court=lineup, score_correction=correction, lineup_known=lineup_known, lineup_margin=lineup_margin, possession=possession, game_id=str(ids[0]), sequence=seq, period=q, seconds_left=remaining, adjusted_clock=adjusted_clock, event_kind=kind,
                   score=score, period_score=tuple(s-o for s,o in zip(score,opening)),
                   game_stats=table(game), period_stats=table(quarter), recent_events=recent.copy())
        prior_score, clock, previous_sequence = score, remaining, seq


def ordered(rows):
    return (dict(row, sequence_number=row['game_play_number'])
            for row in sorted(rows, key=lambda r: r['game_play_number']))


def archive(pbp, schedule, output, limit):
    import pyarrow.parquet as pq
    final = {g['game_id']:g for g in json.loads(schedule.read_bytes())['games'] if g['status']=='final'}
    groups = {}
    for row in pq.read_table(pbp,columns=list(FIELDS)).to_pylist():
        gid = str(row['game_id'])
        if gid in final:
            groups.setdefault(gid, []).append(row)
    games, skipped = {}, {}
    for gid,rows in sorted(groups.items())[:limit]:
        try:
            states = list(replay(ordered(rows)))
            last = states[-1]
            g = final[gid]
            if last['period'] < 4 or last['seconds_left'] or last['score'] != (g['home_score'],g['away_score']):
                raise ValueError('Terminal state does not match final')
        except (TypeError, ValueError) as exc:
            skipped[gid] = str(exc)
            continue
        games[gid] = states
    if not games:
        raise ValueError(f'No verified games: {Counter(skipped.values())}')
    record(output,dict(pbp_sha256=digest(pbp.read_bytes()),schedule_sha256=digest(schedule.read_bytes()),
                       games=games,skipped=skipped))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('pbp','schedule','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--limit',type=int,default=10)
    args=parser.parse_args()
    archive(args.pbp,args.schedule,args.output,args.limit)
