"""Independent game normalization and unambiguous market matching."""
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
from nba_identity import TEAM_NAMES, team_code

ET = ZoneInfo('America/New_York')


def parse_time(value):
    if not isinstance(value, str):
        raise ValueError('Missing timestamp')
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if t.tzinfo is None:
        raise ValueError('Timestamp needs a timezone')
    return t.astimezone(timezone.utc)


def normalize_bdl(raw):
    """The BDL season is START year; our canonical season is END year."""
    home = team_code(raw.get('home_team', {}).get('abbreviation'))
    away = team_code(raw.get('visitor_team', {}).get('abbreviation'))
    if home not in TEAM_NAMES or away not in TEAM_NAMES or home == away:
        raise ValueError('Unknown/duplicate team in BDL game')
    game_date = date.fromisoformat(raw['date'][:10]).isoformat()
    # Official status_state takes precedence, including unknown/canceled.
    state = raw.get('status_state')
    if state is None:
        status = str(raw.get('status', '')).strip().lower()
        if raw.get('postponed'):
            state = 'postponed'
        elif status == 'final':
            state = 'final'
        elif raw.get('period') == 0 and raw.get('datetime'):
            state = 'scheduled'
        else:
            state = 'unknown'
    if raw.get('postponed'):
        state = 'postponed'
    start = parse_time(raw['datetime']).isoformat() if raw.get('datetime') else None
    home_score, away_score = raw.get('home_team_score'), raw.get('visitor_team_score')
    if state == 'final' and (any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (home_score, away_score)) or home_score == away_score):
        raise ValueError('Invalid final score')
    # A named home team does not prove a non-neutral venue. NBA Cup final is neutral.
    neutral = raw.get('neutral_site')
    if not isinstance(neutral, bool):
        neutral = True if raw.get('ist_stage') == 'Championship' else None
    return dict(game_id=str(raw['id']), source='balldontlie', date=game_date,
                season=int(raw['season']) + 1, home=home, away=away, start_utc=start,
                status=state, home_score=home_score if state == 'final' else None,
                away_score=away_score if state == 'final' else None,
                neutral=neutral, postseason=bool(raw.get('postseason', False)))


def validate_games(games):
    if not isinstance(games,list):
        raise ValueError('Canonical games must be a list')
    seen = set()
    for g in games:
        if not isinstance(g,dict):
            raise ValueError('Canonical game must be an object')
        if not isinstance(g.get('game_id'), str) or not g['game_id'].strip():
            raise ValueError('Missing canonical game ID')
        if g['game_id'] in seen:
            raise ValueError('Duplicate independent game ID')
        seen.add(g['game_id'])
        if g['home'] == g['away'] or g['home'] not in TEAM_NAMES or g['away'] not in TEAM_NAMES:
            raise ValueError('Invalid canonical matchup')
        if 'date' in g:
            date.fromisoformat(g['date'])
        if 'season' in g and (isinstance(g['season'],bool) or not isinstance(g['season'],int) or not 1947<=g['season']<=2101):
            raise ValueError('Invalid canonical END-year season')
        if g.get('start_utc') is not None:
            parse_time(g['start_utc'])
        if g.get('neutral') is not None and not isinstance(g['neutral'],bool):
            raise ValueError('Invalid neutral-site flag')
        if g.get('status')=='final':
            scores=(g.get('home_score'),g.get('away_score'))
            if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in scores) or scores[0]==scores[1]:
                raise ValueError('Invalid canonical final score')
    return games


def match_market(row, games, tolerance_seconds=900):
    """Never infer home/away from market outcomes or slug order."""
    teams = {row.get('outcome_0_team'), row.get('outcome_1_team')}
    if None in teams or '' in teams or len(teams) != 2:
        return None, 'INVALID_MARKET_TEAMS'
    try:
        market_start = parse_time(row['game_start_utc'])
    except (ValueError, KeyError, TypeError):
        return None, 'INVALID_MARKET_TIME'
    candidates = []
    for g in games:
        if {g['home'], g['away']} != teams or not g.get('start_utc'):
            continue
        if abs((parse_time(g['start_utc']) - market_start).total_seconds()) <= tolerance_seconds:
            candidates.append(g)
    if len(candidates) != 1:
        return None, 'AMBIGUOUS_SCHEDULE' if candidates else 'NO_SCHEDULE_MATCH'
    game = candidates[0]
    if game['status'] != 'scheduled':
        return None, 'GAME_NOT_SCHEDULED'
    return game, 'MATCHED'
