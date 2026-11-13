"""Compare independent NBA winners to public market resolution. No league cash or orders."""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from nba_identity import team_code
from nba_readonly import get_json
from nba_games import validate_games
from bdl_data import write_json


def judge(market, game, expected_slug):
    result=dict(market_id=str(market.get('id')),event_slug=expected_slug,source_game_id=game['game_id'],
                status='REVIEW',market_resolution_verified=False,league_cash_settlement_verified=False,
                orders_submitted=0)
    if market.get('eventSlug')!=expected_slug:
        result['reason']='EVENT_IDENTITY_UNVERIFIED';return result
    outcomes=market.get('outcomes')
    if not isinstance(outcomes,list) or len(outcomes)!=2:
        result['reason']='UNEXPECTED_OUTCOMES';return result
    codes=[team_code(label) for label in outcomes]
    if None in codes or set(codes)!={game['home'],game['away']}:
        result['reason']='TEAM_IDENTITY_MISMATCH';return result
    if (market.get('sportsMarketType')!='moneyline' or not isinstance(market.get('question'),str)
            or not market['question'] or market['question']!=market.get('eventTitle')):
        result['reason']='NOT_FULL_GAME_MONEYLINE';return result
    if game['status']!='final':
        result['status']='PENDING';result['reason']='INDEPENDENT_RESULT_PENDING';return result
    if market.get('resolved') is not True:
        result['status']='PENDING';result['reason']='MARKET_RESOLUTION_PENDING';return result
    payout=market.get('payout')
    if not isinstance(payout,list) or len(payout)!=2 or any(isinstance(p,bool) or p not in (0,.5,1) for p in payout) or sum(payout)!=1:
        result['reason']='UNEXPECTED_PAYOUT';return result
    hs,vs=game['home_score'],game['away_score']
    if any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in (hs,vs)) or hs==vs:
        result['reason']='INVALID_INDEPENDENT_SCORE';return result
    winner=game['home'] if hs>vs else game['away']
    result.update(independent_winner=winner,payout=payout,outcome_teams=codes)
    if payout==[.5,.5]:
        result['status']='SPLIT_OR_REFUND';result['reason']='NOT_A_BINARY_WIN_LOSS';return result
    market_winner=codes[payout.index(1)]
    result['market_winner']=market_winner
    result['market_resolution_verified']=True
    result['status']='AGREES' if market_winner==winner else 'DISAGREES'
    result['reason']='GLOBAL_MARKET_ONLY_NOT_LEAGUE_SETTLEMENT'
    return result


def audit(market_ids,dataset,fetch=get_json):
    if dataset.get('pagination_complete') is not True: raise ValueError('Complete independent data required')
    games=validate_games(dataset['games'])
    results=[]
    for market_id in market_ids:
        if not re.fullmatch(r'\d+',str(market_id)): raise ValueError('Invalid market ID')
        market=fetch('/api/markets/'+str(market_id))
        if str(market.get('id'))!=str(market_id):raise ValueError('Returned market ID differs from requested ID')
        slug=market.get('eventSlug')
        match=re.fullmatch(r'nba-[a-z0-9]+-[a-z0-9]+-(\d{4}-\d{2}-\d{2})',slug or '')
        teams={team_code(x) for x in market.get('outcomes',[])}
        candidates=[g for g in games if match and g['date']==match.group(1) and {g['home'],g['away']}==teams]
        if len(candidates)!=1:
            results.append({'market_id':str(market_id),'status':'REVIEW','reason':'NO_UNIQUE_INDEPENDENT_GAME'});continue
        results.append(judge(market,candidates[0],slug))
    return dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),results=results,orders_submitted=0,
                note='Retrospective identity/result audit only; not a prospective forecast or profit backtest.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--markets',nargs='+',required=True)
    p.add_argument('--games',type=Path,default=Path('data/sdv/games.json'))
    p.add_argument('--output',type=Path,default=Path('data/resolution_audit.json'))
    args=p.parse_args()
    result=audit(args.markets,json.loads(args.games.read_text(encoding='utf-8')))
    write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,KeyError,TypeError) as exc:raise SystemExit('Resolution audit stopped: '+str(exc))
