"""Build a private local Chinese research status page from saved files. No network."""
import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from nba_forward import locked, verified, score_records
from nba_games import ET, parse_time
from bdl_data import write_json, write_bytes


def optional_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def status_snapshot(root, now):
    ledger=root/'forward'
    if ledger.exists():
        with locked(ledger):records=verified(ledger)
    else:records=[]
    score=score_records(records)
    results={x['freeze_payload_sha256']+':'+x['source_game_id']:x
             for r in records if r['entry']['kind']=='result' for x in r['payload']['outcomes']}
    forecasts=[]
    for record in records:
        payload=record['payload']
        if record['entry']['kind']!='freeze' or not payload['eligible_for_primary']:continue
        for prediction in payload['forecasts']:
            key=record['entry']['payload_sha256']+':'+prediction['source_game_id']
            outcome=results.get(key)
            # A passed scheduled time does not establish that a game really started.
            state='已核对比分' if outcome else '未到计划开赛' if now<parse_time(prediction['game_start_utc']) else '等待赛果核对'
            forecasts.append({k:prediction.get(k) for k in
                              ('market_id','source_game_id','event_slug','team','home_team','away_team',
                               'game_start_utc','probability','shadow_probability','ask','quote_observed_at_utc')} |
                             dict(recorded_at_utc=payload['recorded_at_utc'],state=state,
                                  outcome_0_won=outcome['outcome_0_won'] if outcome else None))
    forecasts.sort(key=lambda p:(p['game_start_utc'],p['source_game_id']))
    dataset=optional_json(root/'sdv/games.json')
    data_summary=None
    if dataset:
        games=dataset.get('games',[])
        source_times=[parse_time(g['source_updated_at_utc']) for g in games if g.get('source_updated_at_utc')]
        newest=max(source_times) if source_times else None
        data_summary=dict(source=dataset.get('source'),completed_at_utc=dataset.get('completed_at_utc'),
                          latest_source_update_utc=newest.isoformat() if newest else None,
                          latest_source_age_hours=(now-newest).total_seconds()/3600 if newest else None,
                          games=len(games),complete=dataset.get('pagination_complete') is True)
    audit=optional_json(root/'resolution_audit.json')
    study=optional_json(root/'feature_study/assessment.json')
    return dict(generated_at_utc=now.isoformat(),execution_allowed=False,orders_submitted=0,
                score=score,forecasts=forecasts,independent_data=data_summary,
                resolution_audit=dict(checked_at_utc=audit.get('checked_at_utc'),
                                      statuses=[r['status'] for r in audit['results']]) if audit else None,
                feature_study={k:study[k] for k in ('exploratory','train_games','raw_elo',
                               'same_window_logistic_control','rest_form_candidate')} if study else None)


def render(snapshot):
    escape=lambda value:html.escape(str(value),quote=True)
    percent=lambda value:'—' if value is None else f'{value:.1%}'
    local=lambda value:parse_time(value).astimezone(ET).strftime('%m-%d %H:%M ET')
    score=snapshot['score'];rows=[]
    for p in snapshot['forecasts']:
        values=(p['away_team']+' @ '+p['home_team'],local(p['game_start_utc']),p['team'],
                percent(p['probability']),percent(p['shadow_probability']),percent(p['ask']),p['state'])
        rows.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>')
    body=''.join(rows) or '<tr><td colspan="7">尚无合格赛前记录</td></tr>'
    metrics=[]
    for version,result in score['model_versions'].items():
        raw=result['raw_model']
        metrics.append(f'<p>模型版本 {escape(version[:12])}：{raw["games"]} 场，命中率 '
                       f'{percent(raw["accuracy"])}，Brier {raw["brier"]:.5f}，log loss {raw["log_loss"]:.5f}。</p>')
    evidence='尚无已结束并核对的前向比赛，不显示命中率。' if not metrics else '样本仍仅供描述，不能据此判断收益。'
    data=snapshot['independent_data']
    data_text='尚无独立赛程文件。'
    if data:
        age=data['latest_source_age_hours']
        freshness='未知' if age is None else '时间异常' if age<0 else '超过24小时' if age>24 else '24小时内'
        data_text=f'{escape(data["source"])} · {data["games"]} 场 · 最近源更新：{freshness}。'
        if data['latest_source_update_utc']:data_text+=' '+escape(local(data['latest_source_update_utc']))
    study=snapshot['feature_study']
    study_text='尚无离线特征研究结果。'
    if study:
        c=study['same_window_logistic_control'];f=study['rest_form_candidate']
        study_text=(f'探索性历史测试 {c["games"]} 场：同窗口 Elo 校准对照 Brier {c["brier"]:.5f}，'
                    f'休息与近期分差候选 {f["brier"]:.5f}。测试期已经查看；候选未替换当前模型。')
    audit=snapshot['resolution_audit']
    audit_text='尚无公开市场结算核验。'
    if audit:
        audit_text=f'回顾性核对 {len(audit["statuses"])} 场，其中 {audit["statuses"].count("AGREES")} 场一致。未验证联赛余额结算。'
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>NBA Quant · 研究状态</title><style>
:root{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#173042;background:#f1f5f7}}
body{{margin:0}}main{{max-width:1150px;margin:auto;padding:38px 24px}}h1{{font-size:32px;margin:10px 0}}
h2{{font-size:21px}}p{{line-height:1.7}}.sub{{color:#607380;font-size:14px}}.badge{{color:#176b56;font-weight:650}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:26px 0}}.card,section{{background:white;border:1px solid #dce6eb;border-radius:14px;padding:22px}}
.card strong{{display:block;font-size:32px;margin-bottom:6px}}section{{margin:18px 0}}.scroll{{overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}}th,td{{text-align:left;padding:14px 10px;border-bottom:1px solid #e7edf1}}
th{{color:#607380;font-weight:550}}.notice{{border-left:4px solid #c99a36;padding-left:16px;color:#66532e}}
@media(max-width:640px){{main{{padding:22px 14px}}.cards{{gap:8px}}.card{{padding:14px}}h1{{font-size:27px}}}}
</style></head><body><main><div class="badge">NBA QUANT / 只读研究</div>
<h1>先记录预测，再等待赛果</h1><p class="sub">状态页生成于 {escape(local(snapshot['generated_at_utc']))} · 本机静态快照，重新生成后才更新</p>
<div class="cards"><div class="card"><strong>{score['qualified_frozen_games']}</strong>合格冻结比赛</div>
<div class="card"><strong>{score['qualified_scored_games']}</strong>已核对赛果</div>
<div class="card"><strong>{score['pending_games']}</strong>等待核对</div></div>
<p class="notice">{evidence} 已提交订单：0。报价上游时间与成交能力未经验证。</p>
<section><h2>前向观察</h2><p class="sub">概率对应“预测球队”；卖价为冻结时的历史公开报价，均非当前报价。校准影子与原模型同时记录。</p>
<div class="scroll"><table><thead><tr><th>客队 @ 主队</th><th>计划开赛</th><th>预测球队</th><th>原始 Elo</th><th>校准影子</th><th>冻结卖价</th><th>状态</th></tr></thead><tbody>{body}</tbody></table></div>
{''.join(metrics)}</section><section><h2>数据与证据</h2><p>{data_text}</p><p>{audit_text}</p>
<p class="sub">本机记录摘要链已校验；它不能替代可信外部时间戳。NBA 比分核对不等于市场或联赛资金结算。</p></section>
<section><h2>候选模型研究</h2><p>{study_text}</p></section>
<p class="sub">更新观察：先运行只读研究；比赛结束后核对独立赛果，再重新生成本页。此页面不连接网络，也没有交易操作。</p>
</main></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--output',type=Path,default=Path('data/status.html'))
    args=parser.parse_args()
    snapshot=status_snapshot(args.data,datetime.now(timezone.utc))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_bytes(args.output,render(snapshot).encode('utf-8'))
    write_json(args.output.with_suffix('.json'),snapshot)
    print('Local research status: '+str(args.output.resolve()))


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,TypeError) as exc:raise SystemExit('Status page stopped: '+str(exc))
