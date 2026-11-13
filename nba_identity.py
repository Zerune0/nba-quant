"""Validate market team identity without assuming outcome order is home/away."""
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo

TEAM_NAMES = {
    'ATL': 'Hawks', 'BOS': 'Celtics', 'BKN': 'Nets', 'CHA': 'Hornets',
    'CHI': 'Bulls', 'CLE': 'Cavaliers', 'DAL': 'Mavericks', 'DEN': 'Nuggets',
    'DET': 'Pistons', 'GSW': 'Warriors', 'HOU': 'Rockets', 'IND': 'Pacers',
    'LAC': 'Clippers', 'LAL': 'Lakers', 'MEM': 'Grizzlies', 'MIA': 'Heat',
    'MIL': 'Bucks', 'MIN': 'Timberwolves', 'NOP': 'Pelicans', 'NYK': 'Knicks',
    'OKC': 'Thunder', 'ORL': 'Magic', 'PHI': '76ers', 'PHX': 'Suns',
    'POR': 'Trail Blazers', 'SAC': 'Kings', 'SAS': 'Spurs', 'TOR': 'Raptors',
    'UTA': 'Jazz', 'WAS': 'Wizards',
}
ALIASES = {name.casefold(): abbr for abbr, name in TEAM_NAMES.items()}
ALIASES.update({abbr.casefold(): abbr for abbr in TEAM_NAMES})
ALIASES.update({'gs': 'GSW', 'ny': 'NYK', 'no': 'NOP', 'sa': 'SAS',
                'pho': 'PHX', 'wsh': 'WAS', 'utah': 'UTA', 'sixers': 'PHI',
                'philadelphia 76ers': 'PHI', 'portland trail blazers': 'POR'})


def team_code(value):
    return ALIASES.get(str(value or '').strip().casefold())


def identity(event, market):
    issues = []
    match = re.fullmatch(r'nba-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2})', event.get('slug', ''))
    slug_codes = [team_code(x) for x in match.groups()[:2]] if match else []
    game = event.get('game') or {}
    teams = game.get('teams') or []
    game_codes = [team_code(t.get('abbr')) for t in teams]
    outcomes = [team_code(x) for x in market.get('outcomes', [])]
    pairs = (slug_codes, game_codes, outcomes)
    if any(len(p) != 2 or None in p or len(set(p)) != 2 for p in pairs):
        issues.append('UNKNOWN_OR_DUPLICATE_TEAM')
    elif not (set(slug_codes) == set(game_codes) == set(outcomes)):
        issues.append('TEAM_MISMATCH')
    start_et = ''
    try:
        start = datetime.fromisoformat(game.get('startTime', '').replace('Z', '+00:00'))
        if start.tzinfo is None:
            raise ValueError('Missing timezone')
        start_et = start.astimezone(ZoneInfo('America/New_York')).isoformat()
        if match and start_et[:10] != match.group(3):
            issues.append('GAME_DATE_MISMATCH')
    except (ValueError, TypeError):
        issues.append('INVALID_START_TIME')
    return dict(outcome_0_team=outcomes[0] if len(outcomes) > 0 else '',
                outcome_1_team=outcomes[1] if len(outcomes) > 1 else '',
                game_start_et=start_et,
                identity_status='PASS' if not issues else 'REVIEW',
                identity_issues=';'.join(issues),
                schedule_verified=False)


def quote_issues(market):
    values = [market.get(k) for k in ('price', 'bestBid', 'bestAsk')]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        return 'MISSING_OR_INVALID_QUOTE'
    if values[1] > values[2]:
        return 'CROSSED_QUOTE'
    return ''
