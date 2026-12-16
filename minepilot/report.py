"""Export completed MinePilot runs to one offline, read-only HTML file."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


def read_run(path: Path):
    summary = json.loads((path / "summary.json").read_text())
    latest = json.loads((path / "latest.json").read_text())
    live = summary["mode"] in ("play", "learn")
    # Strip machine-specific checkpoint directories from the standalone file.
    summary["checkpoint"] = Path(summary["checkpoint"]).name if summary.get("checkpoint") else None
    games = []
    with (path / "episodes.jsonl").open() as stream:
        for line in stream:
            ep = json.loads(line)
            games.append(
                [
                    ep["episode"],
                    int(ep["win"]),
                    round(ep["reward"], 6),
                    round(ep["seconds"], 6),
                    ep["steps"],
                    ep["updates"],
                ]
            )
    if not games or len(games) != summary["games"] or sum(g[1] for g in games) != summary["wins"]:
        raise ValueError(f"{path} 的对局记录与汇总不一致，请等待运行完成")
    trace = {}
    full = {g[0] for g in games}
    if live and (path / "actions.jsonl").is_file():
        with (path / "actions.jsonl").open() as stream:
            for line in stream:
                event = json.loads(line)
                episode = event.pop("episode")
                if episode not in full:
                    continue
                # Store the observed grid only. Black stars mark the reported detonation.
                event["board"] = ["".join("*F#.12345678"[v + 3] for v in row) for row in event["board"]]
                trace.setdefault(episode, []).append(event)
    frame = ""
    if (
        live
        and latest.get("image")
        and latest["episode"] in full
        and latest["step"] == games[-1][4]
        and (path / "frame.jpg").is_file()
    ):
        frame = base64.b64encode((path / "frame.jpg").read_bytes()).decode("ascii")
    return dict(name=path.name, summary=summary, games=games, trace=trace, frame=frame)


def export(paths: list[Path], out: Path):
    runs = [read_run(p) for p in paths]
    data = json.dumps(runs, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # CSS only. The offline page has no server or control endpoint.
    css = (
        Path(__file__)
        .with_name("dashboard.html")
        .read_text()
        .split("<style>", 1)[1]
        .split("</style>", 1)[0]
    )
    html = PAGE.replace("__CSS__", css).replace("__DATA__", data.replace("<", r"\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>MinePilot · 训练与实战记录</title>
<style>
__CSS__
.brand b{color:var(--a)}
#title{font-size:20px}
#source{margin:6px 0 16px;color:var(--dim);overflow-wrap:anywhere}
#choice{width:min(50%,490px)}
.chart{display:block;width:100%;height:154px;margin-top:6px}
.replay{padding:16px 18px;margin-bottom:16px}
.media{display:grid;grid-template-columns:1.4fr 1fr;gap:20px;margin-top:14px}
.media>div{min-width:0}
#board,#sample{display:block;max-width:100%;max-height:390px;margin:auto;object-fit:contain}
.preview{background:#0c1419;border-radius:9px;padding:12px;margin:9px 0}
#actions{font-size:13px;line-height:1.7;margin-top:4px;min-height:2.8em}
#stepbar{flex:1;width:60px;accent-color:var(--a)}
#inspect{background:none;border:0;padding:0;color:var(--a);text-decoration:underline;text-underline-offset:3px}
tr.chosen{background:#1a302d}
td:first-child,th:first-child{padding-left:6px}
td:last-child{padding-right:6px}
td button.link{padding:0;border:0;background:none;color:var(--a)}
td button.link:hover{text-decoration:underline}
@media(max-width:730px){.media{grid-template-columns:1fr}.replay{padding:12px}#title{font-size:16px}.row.mobile{flex-wrap:wrap}#sample{max-height:280px}.kpis{gap:8px}}
</style></head>
<body>
<header><div class="wrap"><div class="brand"><b>▦</b> MinePilot<span>训练与实战记录</span></div>
<select id="choice" aria-label="选择运行记录"></select></div></header>
<main class="wrap">
 <div class="row mobile"><h2 id="title"></h2><span id="version" class="badge"></span></div>
 <div id="source"></div>
 <div class="kpis">
   <div class="panel metric"><div><small>胜率</small><strong class="mint" id="rate"></strong></div><small id="won"></small></div>
   <div class="panel metric"><div><small>平均通关时间</small><strong id="time"></strong></div><small>仅胜局</small></div>
   <div class="panel metric"><div><small>平均奖励</small><strong id="reward"></strong></div><small id="steps"></small></div>
   <div class="panel metric"><div><small>决策耗时中位数</small><strong id="latency"></strong></div><small id="p95"></small></div>
 </div>
 <div class="charts">
   <div class="panel"><div class="row"><h3>奖励曲线</h3><small>单局与近 20 局均值</small></div><canvas id="rewardChart" class="chart"></canvas></div>
   <div class="panel"><div class="row"><h3>胜率曲线</h3><small>近 20 局移动胜率</small></div><canvas id="winChart" class="chart"></canvas></div>
 </div>
 <section class="panel replay" id="replay">
   <div class="row"><h2>真机操作回放</h2><select id="episode" aria-label="选择对局"></select></div>
   <div class="media">
    <div id="record">
     <div class="row"><h3>执行后的识别棋盘</h3><small id="progress"></small></div>
     <div class="preview"><canvas id="board"></canvas></div>
     <div class="row"><button id="prev">上一步</button><input id="stepbar" aria-label="决策步数" type="range" min="0" value="0"><button id="next">下一步</button></div>
     <p id="actions"></p><small id="details"></small>
    </div>
    <div id="snapshot">
     <h3 id="photoTitle"></h3>
     <div class="preview"><img id="sample" alt="真实窗口中裁出的棋盘"></div>
     <small>截图固定为本次运行最后保存的棋盘。回放根据每批操作后的识别结果重绘，橙框表示点击位置，坐标按行、列从 1 开始。触雷时在上次观测中标出最后一次点击。</small>
    </div>
   </div>
 </section>
 <div class="panel recent">
   <div class="row"><h2>全部运行记录</h2><small>点选名称查看详情</small></div>
   <div class="tablewrap"><table><thead><tr><th>记录</th><th>模式</th><th>难度</th><th>策略累计更新</th><th>胜场 / 局数</th><th>胜率</th><th>平均通关时间</th><th>平均奖励</th></tr></thead><tbody id="runs"></tbody></table></div>
 </div>
 <footer>数值环境使用模拟棋盘。真机结果来自 Offline Games 的截图和鼠标操作。训练时策略会探索并更新，评估和推理时使用固定权重。曲线横轴为局次，不足 20 局时使用已有对局。决策耗时仅含策略计算，单局用时从重置完成计至判定结束。</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const runs=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id),put=(id,text)=>{$(id).textContent=text};
const fmt=(v,n=2,unit='')=>Number.isFinite(v)?v.toFixed(n)+unit:'—',pct=v=>fmt(v*100,1,'%');
const mode=s=>({train:'数值训练',eval:'数值评估',play:'真机推理',learn:'真机训练'})[s.mode];
const level=s=>({beginner:'初级',intermediate:'中级',advanced:'高级'})[s.level]||s.level;
const version=s=>s.start_updates===s.updates?String(s.updates):s.start_updates+' → '+s.updates;
const time=s=>s.avg_win_s==null?'—':s.avg_win_s<0.1?fmt(s.avg_win_s*1000,2,' ms'):fmt(s.avg_win_s,3,' s');
let run,steps=[];
function scale(canvas,w,h){
 const d=Math.min(2,window.devicePixelRatio||1);canvas.width=w*d;canvas.height=h*d;
 const ctx=canvas.getContext('2d');ctx.scale(d,d);return ctx;
}
function graph(win){
 const c=$(win?'winChart':'rewardChart'),w=c.clientWidth,h=c.clientHeight,g=scale(c,w,h),data=run.games;
 const v=data.map(e=>e[win?1:2]);let sum=0;
 const avg=v.map((x,i)=>{sum+=x-(i>=20?v[i-20]:0);return sum/Math.min(i+1,20)});
 let lo=0,hi=win?1:0;
 if(!win)for(const x of v){lo=Math.min(lo,x);hi=Math.max(hi,x)}
 if(lo===hi){lo--;hi++}
 const x=i=>44+(w-54)*i/Math.max(1,v.length-1),y=t=>10+(h-36)*(hi-t)/(hi-lo);
 g.font='11px -apple-system,sans-serif';g.fillStyle='#9bacbb';g.textAlign='right';
 for(let j=0;j<=4;j++){
  const n=lo+j*(hi-lo)/4;g.fillText(win?fmt(n*100,0,'%'):fmt(n),37,y(n)+4);
  g.strokeStyle='#293741';g.beginPath();g.moveTo(44,y(n));g.lineTo(w-10,y(n));g.stroke();
 }
 const ticks=Math.min(v.length,w>400?6:4);
 for(let j=0;j<ticks;j++){
  const i=Math.round((v.length-1)*j/Math.max(1,ticks-1));g.textAlign=j===0?'left':j===ticks-1?'right':'center';g.fillText('#'+data[i][0],x(i),h-5);
 }
 function line(values,color,t){
  g.strokeStyle=g.fillStyle=color;g.lineWidth=t;g.lineJoin='round';g.beginPath();
  values.forEach((z,i)=>g.lineTo(x(i),y(z)));g.stroke();
  g.beginPath();g.arc(x(v.length-1),y(values.at(-1)),2.8,0,2*Math.PI);g.fill();
 }
 if(!win)line(v,'#384b59',.85);
 line(avg,win?'#59dfba':'#87b7ff',2);
}
function replay(){
 if(!steps.length)return;
 const bar=$('stepbar'),i=Number(bar.value),e=steps[i],b=e.board,h=b.length,w=b[0].length;
 $('prev').disabled=!i;$('next').disabled=i===steps.length-1;
 put('progress','第 '+e.step+' / '+steps.length+' 步 · '+fmt(e.elapsed,3,' s'));
 const c=$('board'),size=32,g=scale(c,w*size,h*size);
 c.style.width='min(100%, '+(390*w/h)+'px)';
 g.textAlign='center';g.textBaseline='middle';g.font='bold 20px -apple-system,sans-serif';
 const colors=['','#83baff','#6ee6ae','#ff938b','#bea5ff','#f4ad7a','#75dae2','#f7eeee','#b3c0ca'];
 b.forEach((row,r)=>[...row].forEach((v,j)=>{
   const x=j*size,y=r*size;
   g.fillStyle=v==='*'?'#bd4942':v==='F'?'#4b3936':v==='#'?'#344856':'#18252d';
   g.fillRect(x+.75,y+.75,size-1.5,size-1.5);
   if(v!=='.'&&v!=='#'){g.fillStyle=v==='F'?'#ffb48e':colors[v]||'white';g.fillText(v==='*'?'✹':v==='F'?'⚑':v,x+16,y+17)}
 }));
 g.strokeStyle='#ffbb65';g.lineWidth=2;
 put('actions',e.actions.map(([k,r,c])=>{
   g.strokeRect(c*size+1.5,r*size+1.5,size-3,size-3);
   return ({open:'翻开',chord:'连开',flag:'插旗'})[k]+' ('+(r+1)+', '+(c+1)+')';
 }).join('　'));
 const phase=['开局','约束推理',e.exact?'精确计数后推测':'近似概率推测'][e.phase];
 put('details',[phase,'风险 '+pct(e.risk),'奖励 '+fmt(e.reward,3),'决策 '+fmt(e.latency_ms,2,' ms'),e.outcome==='win'?'已通关':e.outcome==='loss'?'已触雷':''].filter(Boolean).join(' · '));
}
function episode(){
 steps=run.trace[$('episode').value]||[];$('stepbar').value=0;$('stepbar').max=Math.max(0,steps.length-1);replay();
}
function select(i){
 $('choice').value=i;run=runs[i];const s=run.summary;
 put('title',mode(s)+' · '+level(s)+' · '+run.name);
 put('version','策略累计更新 '+version(s));
 const info=[s.checkpoint?'初始权重 '+s.checkpoint:'初始策略未训练','权重变化 L2 '+fmt(s.weight_delta_l2,4),'每步最多 '+s.batch+' 次操作'];
 if(s.lr!=null)info.push('学习率 '+s.lr);
 if(['train','eval'].includes(s.mode))info.push('命令行种子 '+s.seed);
 put('source',info.join('　·　'));
 put('won',s.wins+' / '+s.games+' 局');put('rate',pct(s.rate));put('time',time(s));
 put('reward',fmt(s.avg_reward,3));put('steps',fmt(s.avg_steps,1)+' 步 / 局');
 put('latency',fmt(s.policy_ms_p50,2,' ms'));put('p95','P95 '+fmt(s.policy_ms_p95,2,' ms'));
 graph(false);graph(true);
 const eps=run.games.filter(e=>run.trace[e[0]]);
 $('replay').hidden=!eps.length&&!run.frame;
 $('episode').hidden=$('record').hidden=!eps.length;$('snapshot').hidden=!run.frame;
 if(run.frame){$('sample').src='data:image/jpeg;base64,'+run.frame;put('photoTitle','真机截图 · 第 '+run.games.at(-1)[0]+' 局结束')}
 $('episode').replaceChildren(...eps.map(e=>new Option('第 '+e[0]+' 局 · '+(e[1]?'通关':'触雷')+' · '+fmt(e[3],3,' s'),e[0])));
 episode();Array.from($('runs').rows).forEach((r,j)=>r.classList.toggle('chosen',i===j));
}
runs.forEach((r,i)=>{
 const s=r.summary;$('choice').add(new Option(mode(s)+' · '+level(s)+' / '+r.name,i));
 const row=$('runs').insertRow(),btn=document.createElement('button');
 btn.textContent=r.name;btn.className='link';btn.onclick=()=>{select(i);window.scrollTo(0,0)};row.insertCell().append(btn);
 [mode(s),level(s),version(s),s.wins+' / '+s.games,pct(s.rate),time(s),fmt(s.avg_reward,3)].forEach(v=>row.insertCell().textContent=v);
});
$('choice').onchange=e=>select(Number(e.target.value));$('episode').onchange=episode;
$('stepbar').oninput=replay;
$('prev').onclick=()=>{$('stepbar').stepDown();replay()};
$('next').onclick=()=>{$('stepbar').stepUp();replay()};
window.onresize=()=>{graph(false);graph(true)};
select(0);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出可离线浏览的 MinePilot 多次运行记录")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out 请指定 HTML 文件")
    export(args.runs, args.out)
    print(args.out)
