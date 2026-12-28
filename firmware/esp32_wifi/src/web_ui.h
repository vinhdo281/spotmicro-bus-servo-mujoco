#pragma once
#include <pgmspace.h>

static const char WEB_UI_HTML[] PROGMEM = R"HTML(<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>SpotMicro Wi-Fi Control</title>
<style>
:root{color-scheme:dark;--bg:#0b0d10;--card:#171a20;--well:#232830;--line:rgba(255,255,255,.1);--ink:#f0f3f7;--mute:#9aa4b2;--b:#338ced;--g:#16a34a;--r:#dc2626;--w:#eab308}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,sans-serif;padding-bottom:24px}
header{position:sticky;top:0;z-index:9;background:var(--card);border-bottom:1px solid var(--line);padding:10px 14px;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
header h1{margin:0;font-size:15px}
.pill{background:var(--well);padding:3px 9px;border-radius:999px;font-size:12.5px;font-variant-numeric:tabular-nums}
.tabs{display:flex;background:var(--card);border-bottom:1px solid var(--line);padding:0 12px}
.tb{background:none;border:0;border-bottom:3px solid transparent;padding:10px 14px;color:var(--mute);font-weight:600;cursor:pointer}
.tb.on{color:var(--ink);border-bottom-color:var(--b)}
.pane{display:none;padding:12px}.pane.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin-bottom:12px}
.card h2{margin:0 0 8px;font-size:14px;color:var(--b)}
button{background:var(--well);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font:inherit;cursor:pointer}
button:active{transform:scale(.98)}button.on{background:#16324f;border-color:var(--b)}
button.danger{background:#5a191b;border-color:#991b1b;font-weight:700}
button.good{background:#144326;border-color:#15803d;font-weight:600}
.btns{display:flex;flex-wrap:wrap;gap:7px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
#joy{display:block;margin:6px auto;width:220px;height:220px;touch-action:none}
.row{display:flex;align-items:center;gap:8px;margin:6px 0}.row label{min-width:92px;color:var(--mute);font-size:13px}.row input[type=range]{flex:1;accent-color:var(--b)}
.cj{background:var(--well);border-radius:10px;padding:9px 10px;margin-bottom:8px}
.cj-h{display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:13px}
.cj input[type=number]{width:64px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:3px 6px}
.hint{font-size:12px;color:var(--mute);margin-top:4px}
#log{background:#090b0e;color:#86efac;border:1px solid var(--line);border-radius:8px;padding:8px;font:12px/1.4 monospace;height:120px;overflow:auto;white-space:pre-wrap}
</style></head><body>
<header>
<h1>SpotMicro Wi-Fi</h1>
<span class="pill" id="p_st">IDLE</span>
<span class="pill" id="p_v">-- V</span>
<span class="pill" id="p_pr">P 0° · R 0°</span>
<span class="pill" id="p_sv">Servo 0/12</span>
<span class="pill" id="p_hz">0 Hz</span>
<span id="p_msg" style="color:var(--w);font-size:12.5px"></span>
</header>
<div class="tabs">
<button class="tb on" data-t="drive">Điều khiển</button>
<button class="tb" data-t="calib">Calib Servo &amp; Góc 0</button>
</div>

<div id="t_drive" class="pane on">
<div class="card"><h2>Chế độ &amp; An toàn</h2>
<div class="btns">
<button class="danger" onclick="sendCmd('stop')">DỪNG KHẨN (STOP)</button>
<button class="good" onclick="sendCmd('stand')">Đứng 4 chân</button>
<button onclick="sendCmd('run')">Chạy 4 chân</button>
<button onclick="sendCmd('stand2')">Đứng 2 chân</button>
<button onclick="sendCmd('sit2')">Ngồi xuống (2→4)</button>
</div>
<div class="btns" style="margin-top:8px">
<button id="b_vmc" onclick="tog('vmc')">VMC: Bật</button>
<button id="b_slp" onclick="tog('slope')">Bù dốc 2 chân: Bật</button>
<button id="b_rec" onclick="tog('autorec')">Tự đứng dậy: Bật</button>
<button onclick="sendCmd('imu')">Xem IMU</button>
<button onclick="sendCmd('status')">Trạng thái</button>
</div></div>

<div class="grid2">
<div class="card"><h2>Cần lái (Tiến / Lùi / Xoay)</h2>
<svg id="joy" viewBox="-110 -110 220 220">
<circle r="86" fill="#232830" stroke="#444"/><path d="M0-86V86M-86 0H86" stroke="#444"/>
<g fill="#9aa4b2" font-size="11" text-anchor="middle"><text y="-92">Tiến</text><text y="102">Lùi</text><text x="-95" y="4">Trái</text><text x="95" y="4">Phải</text></g>
<line id="jl" stroke="#338ced" stroke-width="5" stroke-linecap="round"/><circle id="jk" r="22" fill="#338ced" stroke="#171a20" stroke-width="3"/></svg>
<div class="hint" id="cmdtxt" style="text-align:center">vx 0.00 · vy 0.00 · wz 0.00</div>
<div class="btns" style="justify-content:center;margin-top:8px">
<button class="danger" onclick="setV(0,0,0)">Dừng bước</button>
<button id="b_hold" class="on" onclick="holdMode=!holdMode;this.classList.toggle('on',holdMode)">Giữ lệnh</button>
</div></div>

<div class="card"><h2>Đi ngang Trái / Phải &amp; Lệnh nhanh</h2>
<div class="btns">
<button onclick="setV(0,0.16,0)">← Đi ngang trái</button>
<button onclick="setV(0,-0.16,0)">→ Đi ngang phải</button>
<button id="b_strafe" onclick="toggleStrafe()">Kịch bản Trái ↔ Phải</button>
</div>
<div class="btns" style="margin-top:8px">
<button onclick="setV(0.18,0,0)">Tiến chậm</button>
<button onclick="setV(0.30,0,0)">Tiến thường</button>
<button onclick="setV(-0.18,0,0)">Lùi</button>
<button onclick="setV(0,0,0.5)">Xoay trái</button>
<button onclick="setV(0,0,-0.5)">Xoay phải</button>
</div>
<div class="row" style="margin-top:10px"><label>Đi ngang (vy)</label><input type="range" id="r_vy" min="-0.2" max="0.2" step="0.01" value="0" oninput="setV(curV[0],+this.value,curV[2])"><span id="o_vy">0.00</span></div>
<div class="hint">Khi giữ Wi-Fi, ESP32 tự gửi nhịp 10 Hz sang STM32. Mất sóng &gt; 0,5 s robot tự đứng yên an toàn.</div>
</div></div>

<div class="card"><h2>Nhật ký &amp; Lệnh trực tiếp tới STM32</h2>
<div id="log"></div>
<div class="row" style="margin-top:6px"><input id="cli" placeholder="Ví dụ: bench, show, scan, v 0.2 0 0..." style="flex:1;background:var(--well);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:7px 10px"><button onclick="sendCli()">Gửi</button></div>
</div></div>

<div id="t_calib" class="pane">
<div class="card"><h2>Calib Servo &amp; Góc 0 lắp ráp tối ưu (tâm 1500 · 270°)</h2>
<div class="hint" style="margin-bottom:8px">
<b>1)</b> Kê robot lên giá. Bấm <b>Góc lắp 90°</b> (vai 0°, hông −44,34° thẳng đứng, gối −2,48° vuông góc chữ L) để vặn ốc cần servo chính xác không cần thước đo góc.<br>
<b>2)</b> Bấm <b>Về góc 0</b> kiểm tra dáng đứng chuẩn, nhích ±1° từng khớp, bấm <b>Đặt làm 0</b> rồi <b>Lưu Flash STM32</b>.</div>
<div class="btns">
<button class="on" onclick="sendCmd('mount90')">Góc lắp 90°</button>
<button onclick="sendCmd('home0')">Về góc 0</button>
<button onclick="sendCmd('mid1500')">Tâm 1500</button>
<button class="danger" onclick="sendCmd('release')">Nhả lực</button>
<button onclick="sendCmd('scan')">Quét ID</button>
<button onclick="sendCmd('zero')">Đặt 12 khớp làm 0</button>
<button class="good" onclick="sendCmd('save')">Lưu Flash STM32</button>
</div></div>
<div class="grid2" id="cgrid"></div>
</div>

<script>
const $=id=>document.getElementById(id);
const LEG=["Trước trái (FL)","Trước phải (FR)","Sau trái (RL)","Sau phải (RR)"],JN=["Vai","Hông","Gối"],M90=[0,-44.34,-2.48];
let S={vmc:1,slp:1,rec:1,c:Array(12).fill(-1),z:Array(12).fill(1500),sg:Array(12).fill(1),id:[1,2,3,4,5,6,7,8,9,10,11,12],q:Array(12).fill(0)};
let curV=[0,0,0],holdMode=true,strafeOn=false,strafeT=0,joyOn=false;
document.querySelectorAll(".tb").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tb").forEach(x=>x.classList.toggle("on",x===b));$("t_drive").classList.toggle("on",b.dataset.t==="drive");$("t_calib").classList.toggle("on",b.dataset.t==="calib")});
function log(t){const el=$("log");el.textContent+=t+"\n";if(el.textContent.length>4000)el.textContent=el.textContent.slice(-3000);el.scrollTop=el.scrollHeight}
async function sendCmd(cmd){
 if(cmd==="stop"||cmd==="release"){strafeOn=false;curV=[0,0,0];$("b_strafe").classList.remove("on");updateJoy()}
 try{const r=await (await fetch("/api/cmd",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({cmd})})).json();log("> "+cmd+(r.reply?"\n"+r.reply:""))}catch(e){log("! Lỗi gửi: "+cmd)}
}
function sendCli(){const v=$("cli").value.trim();if(!v)return;$("cli").value="";sendCmd(v)}
$("cli").onkeydown=e=>{if(e.key==="Enter")sendCli()};
function tog(k){const v=k==="vmc"?!S.vmc:k==="slope"?!S.slp:!S.rec;sendCmd(k+" "+(v?1:0))}
function setV(vx,vy,wz){
 strafeOn=false;$("b_strafe").classList.remove("on");
 curV=[+vx.toFixed(2),+vy.toFixed(2),+wz.toFixed(2)];
 $("r_vy").value=curV[1];$("o_vy").textContent=curV[1].toFixed(2);
 updateJoy();pushV();
}
function toggleStrafe(){strafeOn=!strafeOn;strafeT=0;$("b_strafe").classList.toggle("on",strafeOn);if(!strafeOn){curV=[0,0,0];updateJoy();pushV()}}
function updateJoy(){
 const x=-86*curV[2]/0.8,y=-86*(curV[0]>=0?curV[0]/0.35:-curV[0]/0.25);
 $("jk").setAttribute("cx",x);$("jk").setAttribute("cy",y);$("jl").setAttribute("x2",x);$("jl").setAttribute("y2",y);
 $("cmdtxt").textContent=`vx ${curV[0].toFixed(2)} · vy ${curV[1].toFixed(2)} · wz ${curV[2].toFixed(2)}`;
}
const joy=$("joy");
function jmv(e){const r=joy.getBoundingClientRect();let x=(e.clientX-r.left)/r.width*220-110,y=(e.clientY-r.top)/r.height*220-110;const n=Math.hypot(x,y);if(n>86){x*=86/n;y*=86/n}
 if(Math.abs(x)<10)x=0;if(Math.abs(y)<10)y=0;
 setV(y<0?-y/86*0.35:y/86*0.25,0,-x/86*0.8)}
joy.onpointerdown=e=>{joyOn=true;joy.setPointerCapture(e.pointerId);jmv(e)};
joy.onpointermove=e=>{if(joyOn)jmv(e)};joy.onpointerup=joy.onpointercancel=()=>{if(!joyOn)return;joyOn=false;if(!holdMode)setV(0,0,0)};
async function pushV(){try{await fetch(`/api/v?vx=${curV[0]}&vy=${curV[1]}&wz=${curV[2]}`,{method:"POST"})}catch(e){}}
setInterval(()=>{
 if(strafeOn){
  strafeT=(strafeT+0.1)%13.0;
  const vy=strafeT<2?0:strafeT<6.5?0.16:strafeT<8.5?0:-0.16;
  curV=[0,vy,0];$("r_vy").value=vy;$("o_vy").textContent=vy.toFixed(2);updateJoy();
 }
 if(curV[0]||curV[1]||curV[2]||strafeOn)pushV();
},100);
function buildCal(){
 const g=$("cgrid");g.innerHTML="";
 LEG.forEach((ln,li)=>{
  const c=document.createElement("div");c.className="card";c.innerHTML=`<h2>${ln}</h2>`;
  JN.forEach((jn,ki)=>{
   const j=3*li+ki,d=document.createElement("div");d.className="cj";
   d.innerHTML=`<div class="cj-h"><b>#${j} ${jn}</b><span id="cs_${j}">0° · xung --</span></div>
   <div class="btns" style="margin-bottom:6px;align-items:center">
    ID <input type="number" id="ci_${j}" min="0" max="254" onchange="sendCmd('map ${j} '+this.value)">
    <button id="cd_${j}" onclick="sendCmd('dir ${j} '+(S.sg[${j}]>0?-1:1))">+1</button>
    Zero <input type="number" id="cz_${j}" min="500" max="2500" onchange="sendCmd('setzero ${j} '+this.value)">
   </div>
   <div class="btns">
    <button onclick="sendCmd('jog ${j} -5')">−5°</button><button onclick="sendCmd('jog ${j} -1')">−1°</button>
    <button onclick="sendCmd('goto ${j} 0')">0°</button><button onclick="sendCmd('jog ${j} 1')">+1°</button><button onclick="sendCmd('jog ${j} 5')">+5°</button>
    <button onclick="sendCmd('goto ${j} ${M90[ki]}')">Lắp 90°</button><button class="good" onclick="sendCmd('zero ${j}')">Đặt 0</button>
   </div>`;
   c.appendChild(d);
  });g.appendChild(c);
 });
}
buildCal();
async function poll(){
 try{
  const r=await (await fetch("/api/status")).json();
  if(r.st){
   S=r;
   $("p_st").textContent=r.st;$("p_v").textContent=(r.v||0).toFixed(2)+" V";
   $("p_pr").textContent=`P ${(r.p||0).toFixed(1)}° · R ${(r.r||0).toFixed(1)}°`;
   $("p_sv").textContent=`Servo ${r.sv||0}/12`;$("p_hz").textContent=`${r.hz||0} Hz`;
   $("p_msg").textContent=r.msg||"";
   $("b_vmc").textContent="VMC: "+(r.vmc?"Bật":"Tắt");$("b_vmc").classList.toggle("on",!!r.vmc);
   $("b_slp").textContent="Bù dốc 2 chân: "+(r.slp?"Bật":"Tắt");$("b_slp").classList.toggle("on",!!r.slp);
   $("b_rec").textContent="Tự đứng dậy: "+(r.rec?"Bật":"Tắt");$("b_rec").classList.toggle("on",!!r.rec);
   for(let j=0;j<12;j++){
    $("cs_"+j).textContent=`${(r.q[j]||0).toFixed(1)}° · xung ${r.c[j]}`;
    if(document.activeElement!==$("ci_"+j))$("ci_"+j).value=r.id[j];
    if(document.activeElement!==$("cz_"+j))$("cz_"+j).value=r.z[j];
    $("cd_"+j).textContent=r.sg[j]>0?"+1":"-1";
   }
  }
 }catch(e){$("p_msg").textContent="Mất kết nối ESP32"}
 setTimeout(poll,200);
}
updateJoy();poll();
</script></body></html>)HTML";
