"""Web page that shows how far a training run is and what the monitored quantities mean.

    python isaac_rl/train_monitor.py                         # newest run in isaac_rl/runs, http://127.0.0.1:8770
    python isaac_rl/train_monitor.py --run facet11_walk_s1 --total 3000 --ref facet_walk_s1 --port 8770

It only reads the TensorBoard event files RSL-RL writes (no Isaac, no GPU, small RAM), so it can run while training.
The page refreshes itself every 10 s. --total is the last iteration number of the run (for a resumed run the counter continues,
e.g. 5999 for a 3000-iteration run that started from 3000). --ref draws the reward / episode length of another run in grey for comparison.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
TAGS = ["Train/mean_reward", "Train/mean_episode_length", "Policy/mean_noise_std",
        "Episode/terrain_level", "Episode/terrain_fall_frac", "Episode/terrain_walk_ok",
        "Episode/terrain_level_climb", "Episode/level_tilt", "Episode/level_bumps", "Episode/level_blocks", "Episode/lift_rear_cm", "Episode/lift_front_cm", "Loss/entropy", "Loss/surrogate",
        "Loss/value_function", "Loss/symmetry", "Loss/learning_rate", "Perf/total_fps", "Perf/collection time", "Perf/learning_time"]
MAXPTS = 700
_cache: dict[str, tuple[float, float, dict]] = {}


def read_scalars(path: str) -> dict[str, list[tuple[int, float, float]]]:
    """Scalars of a TensorBoard event file -> {tag: [(step, wall_time, value)]}. Reads the record framing and the Event
    proto directly: TensorBoard's EventAccumulator needs ~800 MB of RAM, which Isaac needs while it trains."""
    import struct

    from tensorboard.compat.proto import event_pb2
    out: dict[str, list] = {}
    with open(path, "rb") as fh:
        data = fh.read()
    i = 0
    while i + 12 <= len(data):
        (n,) = struct.unpack("<Q", data[i:i + 8])
        if i + 12 + n + 4 > len(data):      # record still being written
            break
        ev = event_pb2.Event.FromString(data[i + 12:i + 12 + n])
        i += 12 + n + 4
        for v in ev.summary.value:
            if v.HasField("simple_value"):
                out.setdefault(v.tag, []).append((ev.step, ev.wall_time, v.simple_value))
    return out


def event_file(run: str) -> str | None:
    fs = glob.glob(os.path.join(RUNS, run, "events.out.tfevents.*"))
    return max(fs, key=os.path.getmtime) if fs else None


def list_runs() -> list[str]:
    rs = [(os.path.getmtime(f), os.path.basename(os.path.dirname(f))) for f in glob.glob(os.path.join(RUNS, "*", "events.out.tfevents.*"))]
    return [n for _, n in sorted(rs, reverse=True)]


def load(run: str) -> dict:
    f = event_file(run)
    if not f:
        return {}
    mt = os.path.getmtime(f)
    hit = _cache.get(run)
    if hit and hit[0] == mt and time.time() - hit[1] < 5:
        return hit[2]
    sc = read_scalars(f)
    out = {}
    for t in TAGS:
        s = sc.get(t)
        if not s:
            continue
        step = max(1, len(s) // MAXPTS + (1 if len(s) % MAXPTS else 0))
        sel = s[::step]
        if sel[-1] is not s[-1]:
            sel = sel + [s[-1]]
        out[t] = {"x": [e[0] for e in sel], "y": [e[2] for e in sel], "t": [e[1] for e in sel]}
    ckpts = sorted(int(os.path.basename(p)[6:-3]) for p in glob.glob(os.path.join(RUNS, run, "model_*.pt")) if os.path.basename(p)[6:-3].isdigit())
    out["_ckpts"] = ckpts
    _cache[run] = (mt, time.time(), out)
    return out


HTML = r"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Theo dõi training</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mut:#667085;--line:#e3e6ec;--ac:#2563eb;--ok:#15803d;--warn:#b45309;--bad:#b91c1c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
header{background:#111827;color:#fff;padding:14px 24px;display:flex;flex-wrap:wrap;gap:14px;align-items:center}
header h1{font-size:18px;margin:0 8px 0 0}header label{font-size:12px;color:#cbd5e1}
header select,header input{background:#1f2937;color:#fff;border:1px solid #374151;border-radius:6px;padding:4px 8px;font:inherit}
header input[type=number]{width:84px}
main{max-width:1280px;margin:0 auto;padding:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin-bottom:16px}
.prog{height:22px;background:#e5e7eb;border-radius:11px;overflow:hidden;position:relative}
.prog>div{height:100%;background:linear-gradient(90deg,#2563eb,#38bdf8);transition:width .6s}
.prog span{position:absolute;left:0;right:0;text-align:center;top:0;line-height:22px;font-weight:600;font-size:12px;color:#0f172a;mix-blend-mode:normal}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:12px}
.stat{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:8px 10px}.stat b{display:block;font-size:19px}.stat small{color:var(--mut)}
.diag{border-left:5px solid var(--warn);background:#fffbeb}.diag.ok{border-color:var(--ok);background:#f0fdf4}.diag.bad{border-color:var(--bad);background:#fef2f2}
.diag h3{margin:0 0 4px;font-size:15px}.diag ul{margin:4px 0 0 18px;padding:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px}
.m h2{margin:0;font-size:15px;display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.m .val{font-size:20px;font-weight:700}.m .tr{font-size:12px;margin-left:6px}
.up{color:var(--ok)}.dn{color:var(--bad)}.fl{color:var(--mut)}
canvas{width:100%;height:190px;display:block;margin:8px 0}
.m p{margin:4px 0;color:#374151}.m p b{color:#111}.m .tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;background:#e0e7ff;color:#3730a3;margin-right:4px}
.ctl{display:flex;gap:14px;align-items:center;font-size:12px;color:#cbd5e1}
footer{color:var(--mut);font-size:12px;text-align:center;padding:10px 0 24px}
</style></head><body>
<header><h1>Theo dõi training</h1>
<label>Run <select id="run"></select></label>
<label>Vòng cuối (total) <input id="total" type="number" min="1" value="3000"></label>
<label>So sánh với <select id="ref"><option value="">(không)</option></select></label>
<div class="ctl"><label>Làm mượt <input id="sm" type="range" min="0" max="0.98" step="0.02" value="0.8"></label><span id="upd"></span></div></header>
<main>
<div class="card"><div class="prog"><div id="bar" style="width:0"></div><span id="pct"></span></div>
<div class="stats" id="stats"></div></div>
<div class="card diag" id="diag"></div>
<div class="grid" id="grid"></div>
<div class="card" id="ck"></div>
</main><footer>Số liệu đọc từ file TensorBoard của run, tự cập nhật mỗi 10 giây. 1 vòng (iteration) = 1 lần thu thập dữ liệu của tất cả robot song song + 1 lần cập nhật policy.</footer>
<script>
const M=[
{tag:"Train/mean_reward",title:"Thưởng trung bình mỗi episode",unit:"",dir:1,
 what:"Tổng điểm thưởng robot nhận được trong một lần chạy (episode), trung bình trên tất cả robot. Điểm cộng khi bám lệnh vận tốc, giữ thân thẳng, bước đúng nhịp; điểm trừ khi ngã, giật mạnh, tốn lực.",
 effect:"Đây là mục tiêu mà PPO cố tăng. Tăng đều = policy đang học. Đi ngang kéo dài = đã hội tụ hoặc kẹt. Rơi mạnh = vừa đổi thứ gì đó (ngẫu nhiên hóa, lệnh khó hơn) hoặc học bị hỏng.",
 good:"Tăng và rồi đi ngang ở mức cao. Với chân vát mẫu tốt (facet_walk_s1) khoảng 100–130."},
{tag:"Train/mean_episode_length",title:"Độ dài episode trung bình (bước)",unit:" bước",dir:1,
 what:"Robot sống được bao nhiêu bước điều khiển (mỗi bước 0,02 s, tức 50 Hz) trước khi ngã hoặc hết giờ. Bài đi hai chân giới hạn 15 s = 750 bước.",
 effect:"Cho biết robot có giữ thăng bằng không. Nếu thấp (vài chục bước) thì robot ngã gần như ngay, mọi thứ khác chưa có ý nghĩa. Gần 750 = hầu như không ngã. Thưởng chỉ cao được khi episode dài.",
 good:"Tiến dần tới 600–750."},
{tag:"Policy/mean_noise_std",title:"Độ nhiễu hành động (std)",unit:"",dir:-1,
 what:"Độ lệch chuẩn của nhiễu Gauss cộng vào hành động khi train (rad của sai lệch khớp). Policy tự học giá trị này; ban đầu đặt 0,3.",
 effect:"Quyết định mức thăm dò. Lớn = thử nhiều động tác lạ, học chậm và rung; nhỏ = ổn định, tinh chỉnh. Bình thường nó giảm hoặc giữ nguyên khi thưởng tăng. Nếu std tăng liên tục mà thưởng không tăng, policy không tìm được hướng cải thiện nên PPO đẩy thăm dò lên (do thưởng entropy).",
 good:"Giữ hoặc giảm. Tăng chậm (0,3 → 0,6) vẫn chấp nhận nếu thưởng cao; tăng gần 1 khi thưởng thấp là dấu hiệu kẹt."},
{tag:"Episode/terrain_level",title:"Cấp địa hình trung bình (0–9)",unit:"",dir:1,
 what:"Chỉ có khi train địa hình (--terrain). Mỗi robot ở một hàng độ khó: hàng 9 = dốc 10°, mấp mô ±1,5 cm, bậc 2 cm, khối ±1 cm. Robot đi hết episode không ngã và đủ nửa quãng đường lệnh thì lên một cấp; ngã hoặc tụt lại thì xuống một cấp.",
 effect:"Cho biết policy chịu được địa hình khó tới đâu. Robot vượt cấp 9 bị đưa về một cấp ngẫu nhiên, nên khi đa số đã lên đỉnh, trung bình đứng quanh 5–7 chứ không lên 9.",
 good:"Tăng nhanh lúc đầu rồi đi ngang khoảng 5–7."},
{tag:"Episode/terrain_fall_frac",title:"Tỉ lệ episode bị ngã (địa hình)",unit:"",dir:-1,
 what:"Phần episode (bắt đầu đứng thẳng) mà robot nằm ngã quá 0,3 s.",
 effect:"Ngã nhiều = địa hình đang khó hơn sức policy, curriculum sẽ hạ cấp.",
 good:"Gần 0 (dưới 0,02)."},
{tag:"Episode/terrain_walk_ok",title:"Tỉ lệ đi đủ quãng đường (địa hình)",unit:"",dir:1,
 what:"Phần episode robot đi được ít nhất một nửa quãng đường được lệnh (hoặc lệnh gần như đứng yên).",
 effect:"Thấp = robot kẹt trước bậc / khối hoặc trượt trên dốc dù không ngã.",
 good:"0,85–0,95."},
{tag:"Episode/level_tilt",title:"2 chân: cấp nền nghiêng (0–9)",unit:"",dir:1,
 what:"Chỉ có khi train 2 chân trên nền không phẳng. Cấp 0 ≈ 0,3–0,9°, cấp 4 ≈ 3°, cấp 9 ≈ 6°. Robot hết episode không ngã thì lên một cấp, ngã thì xuống một cấp.",
 effect:"Cho biết robot đứng dậy và đi 2 chân được trên nền nghiêng tới đâu.",
 good:"Tăng dần."},
{tag:"Episode/level_bumps",title:"2 chân: cấp nền mấp mô (0–9)",unit:"",dir:1,
 what:"Như trên, nền mấp mô từ ±1 mm (cấp 0) tới ±8 mm (cấp 9).",effect:"Khả năng chịu nền gồ ghề khi đứng 2 chân.",good:"Tăng dần."},
{tag:"Episode/level_blocks",title:"2 chân: cấp khối lệch (0–9)",unit:"",dir:1,
 what:"Như trên, các ô vuông 24 cm lệch nhau từ ±1 mm (cấp 0) tới ±6 mm (cấp 9).",effect:"Khả năng chịu hai chân sau đứng chênh cao.",good:"Tăng dần."},
{tag:"Episode/terrain_level_climb",title:"Cấp ở các ô phải leo bậc (0–9)",unit:"",dir:1,
 what:"Chỉ tính robot xuất phát dưới đáy hố bậc thang và phải leo lên. Bậc cao khoảng 0,4 cm ở cấp 0, 1 cm ở cấp 3–4, 1,5 cm ở cấp 6–7 và 2 cm ở cấp 9.",
 effect:"Đây là chỉ số chính của v4: tăng nghĩa là robot leo được bậc cao hơn.",
 good:"Tăng dần; trên 5–6 là leo được bậc khoảng 1,5 cm."},
{tag:"Episode/lift_rear_cm",title:"Độ nhấc chân sau",unit:" cm",dir:1,
 what:"Độ cao nhấc gần nhất của hai chân sau so với mặt đất, trung bình mọi robot (kể cả lúc đứng yên nên thấp hơn độ nhấc thật khi đi).",
 effect:"Chân sau nhấc thấp thì tì vào mép bậc và robot kẹt.",
 good:"Tăng so với lúc bắt đầu."},
{tag:"Episode/lift_front_cm",title:"Độ nhấc chân trước",unit:" cm",dir:1,
 what:"Như trên, cho hai chân trước.",
 effect:"Không nên tụt khi chân sau được thưởng thêm.",
 good:"Giữ hoặc tăng."},
{tag:"Loss/entropy",title:"Entropy",unit:"",dir:0,
 what:"Độ ngẫu nhiên của policy (tổng log std các khớp). Thực chất là cách đo khác của độ nhiễu ở trên; chỉ số lớn hơn = ngẫu nhiên hơn.",
 effect:"Hệ số entropy trong PPO thưởng cho sự ngẫu nhiên để khỏi hội tụ quá sớm. Nó tăng cùng lúc với std. Nếu tăng nhanh mà thưởng đứng yên, thưởng entropy đang thắng thưởng nhiệm vụ.",
 good:"Đi xuống chậm hoặc đi ngang theo thưởng."},
{tag:"Loss/value_function",title:"Sai số của critic (value loss)",unit:"",dir:-1,
 what:"Sai số bình phương giữa giá trị mà mạng critic dự đoán và tổng thưởng thực tế sau đó.",
 effect:"Critic càng chính xác thì ước lượng lợi thế (advantage) càng sạch, policy học ổn định hơn. Tăng vọt khi vào giai đoạn mới (robot bắt đầu đi, thưởng lớn hơn) là bình thường; cao kéo dài kèm thưởng thấp nghĩa là thưởng quá nhiễu hoặc robot ngã ngẫu nhiên.",
 good:"Dao động quanh một mức, không tăng đều."},
{tag:"Loss/surrogate",title:"Loss thay thế của PPO (surrogate)",unit:"",dir:0,
 what:"Mức cải thiện kỳ vọng của policy mới so với policy cũ trong mỗi lần cập nhật, đã bị cắt (clip) cho khỏi đi quá xa.",
 effect:"Luôn quanh 0 (khoảng ±0,01) là bình thường vì mỗi bước cập nhật nhỏ. Không dùng để đánh giá policy tốt hay xấu; chỉ cần xem có nổ hay không.",
 good:"Gần 0, không có gai lớn."},
{tag:"Loss/symmetry",title:"Loss đối xứng trái–phải",unit:"",dir:-1,
 what:"Khác biệt giữa hành động của policy trên trạng thái thật và trạng thái lật gương trái–phải (hệ số --mirror_coef 0,5).",
 effect:"Ép dáng đi trái và phải giống nhau, giúp robot không nghiêng hẳn về một bên và bù được sai số lắp ráp. Quá nhỏ hầu như không ảnh hưởng; nếu bị kẹt ở mức cao, nó đang cản policy học dáng bất đối xứng cần thiết.",
 good:"Thấp (< 0,01) và ổn định."},
{tag:"Loss/learning_rate",title:"Tốc độ học (learning rate)",unit:"",dir:0,
 what:"Bước của bộ tối ưu Adam. RSL-RL tự chỉnh theo độ lệch KL giữa policy cũ và mới.",
 effect:"Nếu policy đổi quá nhanh (KL lớn) thì giảm tốc độ học; nếu đổi quá chậm thì tăng. Rơi về mức rất thấp (~1e-5) nghĩa là các lần cập nhật liên tục bị coi là quá mạnh, tức là gradient nhiễu hoặc môi trường quá ngẫu nhiên.",
 good:"Dao động 1e-4 đến 1e-3."},
{tag:"Perf/total_fps",title:"Tốc độ mô phỏng (bước/giây)",unit:" bước/s",dir:0,
 what:"Số bước mô phỏng của tất cả robot xử lý được mỗi giây, gồm cả thu thập lẫn cập nhật.",
 effect:"Quyết định thời gian train: 3000 vòng × 2048 robot × 24 bước. Giảm đột ngột nghĩa là GPU đang bị tranh (Isaac khác, trình duyệt, đánh giá song song). Không ảnh hưởng chất lượng policy.",
 good:"Ổn định (khoảng 13–16 nghìn bước/s trên máy này)."},
{tag:"Perf/collection time",title:"Thời gian thu thập dữ liệu (s/vòng)",unit:" s",dir:0,
 what:"Thời gian mỗi vòng để chạy mô phỏng và sinh hành động.",
 effect:"Chiếm phần lớn thời gian một vòng. Tăng khi nhiều robot còn sống và va chạm nhiều (chân tiếp xúc), nên thường tăng nhẹ khi robot biết đi.",
 good:"~3–5 s."},
{tag:"Perf/learning_time",title:"Thời gian cập nhật policy (s/vòng)",unit:" s",dir:0,
 what:"Thời gian mỗi vòng để tính gradient PPO (và loss đối xứng).",
 effect:"Nhỏ so với thu thập. Chỉ để chẩn đoán tốc độ.",
 good:"~0,2–0,4 s."}
];
const $=id=>document.getElementById(id);
let DATA=null,REF=null;
function ema(y,a){const o=[];let s=null;for(const v of y){s=s===null?v:a*s+(1-a)*v;o.push(s)}return o}
function fmt(v){if(v==null||isNaN(v))return"–";const a=Math.abs(v);if(a>=1000)return v.toFixed(0);if(a>=100)return v.toFixed(1);if(a>=1)return v.toFixed(2);if(a>=0.01)return v.toFixed(3);return v.toExponential(1)}
function hms(s){if(!isFinite(s)||s<0)return"–";const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h+" giờ "+String(m).padStart(2,"0")+" phút"}
function draw(cv,series,xmax){const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,W,H);
 const L=52,R=8,T=8,B=20;let xs=[],ys=[];for(const s of series){xs.push(...s.x);ys.push(...s.y.filter(isFinite))}
 if(!xs.length)return;let x0=Math.min(...xs),x1=Math.max(xmax||0,...xs),y0=Math.min(...ys),y1=Math.max(...ys);if(y1==y0){y1=y0+1}const pad=(y1-y0)*.08;y0-=pad;y1+=pad;
 const X=x=>L+(x-x0)/(x1-x0||1)*(W-L-R),Y=y=>T+(1-(y-y0)/(y1-y0))*(H-T-B);
 g.strokeStyle="#e5e7eb";g.fillStyle="#6b7280";g.font="11px system-ui";g.textAlign="right";
 for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4,y=Y(v);g.beginPath();g.moveTo(L,y);g.lineTo(W-R,y);g.stroke();g.fillText(fmt(v),L-5,y+3)}
 g.textAlign="center";for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;g.fillText(Math.round(v),X(v),H-5)}
 for(const s of series){g.strokeStyle=s.c;g.lineWidth=s.w||1.6;g.globalAlpha=s.a||1;g.beginPath();s.x.forEach((x,i)=>{const px=X(x),py=Y(s.y[i]);i?g.lineTo(px,py):g.moveTo(px,py)});g.stroke();g.globalAlpha=1}}
function build(){const gr=$("grid");gr.innerHTML="";for(const m of M){const d=document.createElement("div");d.className="card m";d.id="m_"+m.tag;
 d.innerHTML=`<h2><span>${m.title}</span><span><span class="val" id="v_${m.tag}">–</span><span class="tr" id="t_${m.tag}"></span></span></h2><canvas id="c_${m.tag}"></canvas>
 <p><span class="tag">là gì</span>${m.what}</p><p><span class="tag">ảnh hưởng</span>${m.effect}</p><p><span class="tag">bình thường</span>${m.good}</p>`;gr.appendChild(d)}}
function render(){if(!DATA)return;const a=+$("sm").value,total=+$("total").value;
 const rw=DATA["Train/mean_reward"]; if(!rw)return;
 const it=rw.x[rw.x.length-1],it0=rw.x[0],now=rw.t[rw.t.length-1],t0=rw.t[0];
 const pct=Math.max(0,Math.min(100,(it-it0)/Math.max(1,total-it0)*100));
 $("bar").style.width=pct+"%";$("pct").textContent=pct.toFixed(1)+"%  (vòng "+it+" / "+total+")";
 const n=rw.x.length,k=Math.min(60,n-1),rate=(rw.x[n-1]-rw.x[n-1-k])/Math.max(1,rw.t[n-1]-rw.t[n-1-k]);
 const eta=rate>0?(total-it)/rate:NaN,age=Date.now()/1000-now,live=age<120;
 const ep=DATA["Train/mean_episode_length"],ns=DATA["Policy/mean_noise_std"],fps=DATA["Perf/total_fps"];
 const last=(d)=>d?d.y[d.y.length-1]:NaN,best=Math.max(...rw.y);
 $("stats").innerHTML=[["Trạng thái",live?"đang chạy":"đã dừng ("+hms(age)+" trước)"],["Đã chạy",hms(now-t0)],["Còn lại (ước tính)",live?hms(eta):"–"],["Tốc độ",(rate*60).toFixed(1)+" vòng/phút"],
  ["Thưởng hiện tại",fmt(last(rw))],["Thưởng cao nhất",fmt(best)],["Episode dài",fmt(last(ep))+" bước"],["Số bước mô phỏng",(it*2048*24/1e6).toFixed(0)+" triệu"]].map(x=>`<div class="stat"><small>${x[0]}</small><b>${x[1]}</b></div>`).join("");
 const cur=(d,w)=>{if(!d)return NaN;const y=d.y.slice(-w);return y.reduce((p,c)=>p+c,0)/y.length};
 let msgs=[],lvl="ok",r0=cur(rw,10),r1=cur({y:rw.y.slice(0,-Math.max(1,Math.floor(n*.2)))},10);
 const refR=REF&&REF["Train/mean_reward"];let refAt=NaN;if(refR){let j=0;while(j<refR.x.length-1&&refR.x[j]<it-it0)j++;refAt=refR.y[j]}
 const e1=cur(ep,10),s1=cur(ns,10),s0=ns?ns.y[0]:NaN;
 if(n<30){msgs.push("Mới chạy được ít vòng, chưa đủ dữ liệu để kết luận.")}
 else{
  if(e1<150){lvl="bad";msgs.push(`Episode chỉ dài ${e1.toFixed(0)} bước (tối đa 750): robot vẫn ngã rất sớm.`)}
  else if(e1<450){if(lvl!="bad")lvl="warn";msgs.push(`Episode dài ${e1.toFixed(0)} / 750 bước: robot còn ngã nhiều.`)}
  else msgs.push(`Episode dài ${e1.toFixed(0)} / 750 bước: robot đứng được phần lớn thời gian.`);
  if(s1>s0*1.8&&r0<(r1*1.15+1)){lvl="bad";msgs.push(`Độ nhiễu hành động tăng ${s0.toFixed(2)} → ${s1.toFixed(2)} mà thưởng gần như đứng yên: policy không tìm được hướng cải thiện (kẹt).`)}
  if(isFinite(refAt)&&r0<refAt*.5){lvl="bad";msgs.push(`Cùng số vòng, run so sánh có thưởng ${fmt(refAt)}, run này ${fmt(r0)} (dưới 50%).`)}
  else if(isFinite(refAt)){msgs.push(`So với run so sánh ở cùng số vòng: ${fmt(r0)} / ${fmt(refAt)}.`)}
  const recent=cur(rw,Math.max(5,Math.floor(n*.1))),before=cur({y:rw.y.slice(0,Math.floor(n*.9))},Math.max(5,Math.floor(n*.1)));
  msgs.push(recent>before*1.03?"Thưởng vẫn đang tăng.":recent<before*.97?"Thưởng đang giảm so với 10% trước đó.":"Thưởng gần như đi ngang trong 10% gần nhất.");
 }
 const dg=$("diag");dg.className="card diag "+(lvl=="ok"?"ok":lvl=="bad"?"bad":"");
 dg.innerHTML="<h3>Nhận xét nhanh ("+(lvl=="ok"?"ổn":lvl=="bad"?"có vấn đề":"cần theo dõi")+")</h3><ul>"+msgs.map(x=>"<li>"+x+"</li>").join("")+"</ul>";
 for(const m of M){const d=DATA[m.tag];if(!d)continue;const cv=$("c_"+m.tag);
  const ser=[];const rf=REF&&REF[m.tag];
  if(rf&&(m.tag=="Train/mean_reward"||m.tag=="Train/mean_episode_length"||m.tag=="Policy/mean_noise_std")){const o=d.x[0],ro=rf.x[0];ser.push({x:rf.x.map(x=>x-ro+o),y:ema(rf.y,a),c:"#94a3b8",w:1.4})}
  ser.push({x:d.x,y:d.y,c:"#2563eb",a:.22,w:1});ser.push({x:d.x,y:ema(d.y,a),c:"#2563eb",w:2});
  draw(cv,ser,m.tag.startsWith("Train")||m.tag.startsWith("Policy")?null:null);
  const v=ema(d.y,a),cv_=v[v.length-1],w=Math.max(3,Math.floor(v.length*.1)),pv=v[Math.max(0,v.length-1-w)],ch=cv_-pv,rel=Math.abs(pv)>1e-9?ch/Math.abs(pv):0;
  $("v_"+m.tag).textContent=fmt(d.y[d.y.length-1])+m.unit;
  const up=Math.abs(rel)<.03?"fl":((ch>0)==(m.dir>=0)?(m.dir==0?"fl":"up"):(m.dir==0?"fl":"dn"));
  $("t_"+m.tag).className="tr "+up;$("t_"+m.tag).textContent=(ch>=0?"▲ ":"▼ ")+(Math.abs(rel)*100).toFixed(0)+"% / 10% gần nhất"}
 const ck=DATA._ckpts||[];$("ck").innerHTML="<b>Checkpoint đã lưu ("+ck.length+"):</b> "+(ck.length?ck.slice(-12).join(", ")+(ck.length>12?" …":""):"chưa có")+" — mỗi 100 vòng lưu một file <code>model_N.pt</code>; chọn bản tốt nhất bằng đánh giá MuJoCo, không phải bản cuối."}
async function init(){const rs=await (await fetch("/api/runs")).json();const q=new URLSearchParams(location.search);
 const sel=$("run"),rf=$("ref");for(const r of rs.runs){sel.add(new Option(r,r));rf.add(new Option(r,r))}
 sel.value=q.get("run")||rs.default_run;if(rs.ref)rf.value=rs.ref;if(q.get("ref")!=null)rf.value=q.get("ref");
 const tot=q.get("total")||localStorage.getItem("tot_"+sel.value)||rs.total;$("total").value=tot;
 build();sel.onchange=()=>{const t=localStorage.getItem("tot_"+sel.value);if(t)$("total").value=t;load()};rf.onchange=load;$("total").onchange=()=>{localStorage.setItem("tot_"+sel.value,$("total").value);render()};$("sm").oninput=render;
 window.onresize=render;await load();setInterval(load,10000)}
async function load(){try{DATA=await (await fetch("/api/data?run="+encodeURIComponent($("run").value))).json();const r=$("ref").value;REF=r?await (await fetch("/api/data?run="+encodeURIComponent(r))).json():null;
 $("upd").textContent="cập nhật "+new Date().toLocaleTimeString();render()}catch(e){$("upd").textContent="lỗi: "+e}}
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    cfg: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._send(HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif u.path == "/api/runs":
            rs = list_runs()
            self._send(json.dumps({"runs": rs, "default_run": self.cfg["run"] or (rs[0] if rs else ""), "ref": self.cfg["ref"],
                                   "total": self.cfg["total"]}).encode(), "application/json")
        elif u.path == "/api/data":
            run = parse_qs(u.query).get("run", [""])[0]
            if not run or "/" in run or "\\" in run or ".." in run:
                return self._send(b"{}", "application/json")
            try:
                self._send(json.dumps(load(run)).encode(), "application/json")
            except Exception as e:  # event file being written
                self._send(json.dumps({"error": str(e)}).encode(), "application/json")
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--run", default="", help="run directory name under isaac_rl/runs (default: newest)")
    ap.add_argument("--total", type=int, default=3000, help="last iteration number of the run")
    ap.add_argument("--ref", default="", help="run to draw in grey for comparison")
    a = ap.parse_args()
    H.cfg = {"run": a.run, "total": a.total, "ref": a.ref}
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
