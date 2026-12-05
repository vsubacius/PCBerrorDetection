// The phone page for full-board comparison (pku_full build), served at /full.
//
// Everything that needs the whole photo runs here, in the phone's browser, so
// the chip never holds more than one region:
//   1. the photo is read at full resolution (up to 16 MP, the iOS canvas limit);
//   2. the four corner squares are found on a small copy (darkest blobs that
//      are filled squares, the four that best form the sheet's rectangle), the
//      small square beside one of them says which corner is top-left, and each
//      centre is refined on the full-resolution pixels;
//   3. a homography maps board pixels (22.4 px/mm, as in training) to the photo;
//   4. for each 640x640 region the TEMPLATE and TEST photos are resampled
//      side by side (each with the 6 px margin the chip's shift search needs)
//      and sent as one JPEG; the chip answers with what every model fired;
//   5. the answers are merged on one global tile grid: a defect counts once if
//      any region finds it, a false alarm counts once per (tile, class).

#pragma once

namespace pcb::phone {

const char kFullPage[] = R"HTML(<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PCB S3 full board</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;margin:14px;max-width:760px}
h1{font-size:20px;margin:0 0 10px}
select,button{font-size:17px;padding:11px;width:100%;margin:5px 0;border-radius:10px}
button{background:#1d6b3a;color:#fff;border:0}
button.b{background:#2b4f8a}
button.g{background:#666}
button:disabled{opacity:.5}
canvas{width:100%;border-radius:8px;background:#eee;margin:6px 0}
pre{white-space:pre-wrap;font-size:12px;background:#f2f2f2;padding:8px;border-radius:8px;max-height:220px;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0}
td,th{border-bottom:1px solid #ddd;padding:5px 4px;text-align:left}
#st{font-size:15px;margin:8px 0;font-weight:600}
.row{display:flex;gap:8px}.row>*{flex:1}
.lg span{display:inline-block;margin-right:10px;font-size:13px}
</style></head><body>
<h1>Full board comparison</h1>
<a href="/">&larr; single-sheet page</a>
<div class="row"><div><label>Board</label><select id="bd"></select></div>
<div id="tsw"><label>Test sheet</label><select id="ts"></select></div></div>
<div id="cw" style="display:none"><label>Size printed on the custom sheets (width x height)</label>
<div class="row"><input id="cwv" inputmode="numeric" placeholder="2920" style="font-size:17px;padding:10px"><input id="chv" inputmode="numeric" placeholder="2320" style="font-size:17px;padding:10px"></div></div>
<label><input type="checkbox" id="direct"> the files are the board images themselves (no print, no corner squares)</label>
<button id="bt" class="b">1. Photo of the full TEMPLATE sheet</button>
<button id="bc">2. Photo of the TEST sheet &rarr; check the whole board</button>
<div class="row"><button id="rr" class="g">Run again</button><button id="sp" class="g">Stop</button></div>
<input type="file" id="file" accept="image/*" style="display:none">
<div id="st">Pick the board, then photograph its TEMPLATE sheet: the whole sheet, all 4 corner squares in view, straight down, even light.</div>
<canvas id="dbg" height="10"></canvas>
<label>Show the results of</label><select id="mv"></select>
<div class="lg"><span style="color:#0a0">&#9632; defect found</span><span style="color:#d00">&#9632; defect missed</span><span style="color:#f80">&#9633; false alarm</span><span style="color:#08f">&#9633; correct firing</span></div>
<canvas id="res" height="10"></canvas>
<table id="tb"></table>
<pre id="log"></pre>
<script>
const $=id=>document.getElementById(id);
let CFG=null,TPL=null,TST=null,results=[],stop=false,busy=false,action='t';
const log=s=>{$('log').textContent+=s+'\n';$('log').scrollTop=1e9;};
const st=s=>{$('st').textContent=s;};
function custom(){return $('bd').value==='custom';}
function origins(L){const xs=[];for(let x=0;x+640<=L;x+=600)xs.push(x);if(xs[xs.length-1]+640<L)xs.push(L-640);return xs;}
function board(){
  if(!custom())return CFG.boards[+$('bd').value];
  const w=+$('cwv').value,h=+$('chv').value,b0=CFG.boards[0];
  if(!(w>=640&&h>=640&&(w-640)%120===0&&(h-640)%120===0))throw 'type the size printed on the custom sheet (for example 2920 x 2320)';
  const regions=[];for(const y of origins(h))for(const x of origins(w))regions.push([x,y]);
  return {name:'custom',custom:true,w,h,fid:b0.fid,off:b0.off,mark:b0.mark,mdx:b0.mdx,regions,tests:[{name:'custom',boxes:[]}]};
}
function test(){return custom()?0:+$('ts').value;}
async function init(){
  CFG=await (await fetch('/fullboard.json')).json();
  CFG.boards.forEach((b,i)=>{const o=document.createElement('option');o.value=i;o.text='Board '+b.name+' ('+b.regions.length+' regions)';$('bd').appendChild(o);});
  {const o=document.createElement('option');o.value='custom';o.text='Custom board (any PCB, no labels)';$('bd').appendChild(o);}
  CFG.models.forEach((m,i)=>{const o=document.createElement('option');o.value=i;o.text=m.key+(m.gate?' (gate on)':' (no gate)');$('mv').appendChild(o);});
  fillTests();
}
function fillTests(){
  $('ts').innerHTML='';$('cw').style.display=custom()?'block':'none';$('tsw').style.visibility=custom()?'hidden':'visible';
  if(custom())return;
  board().tests.forEach((t,i)=>{const o=document.createElement('option');o.value=i;
    const k=[...new Set(t.boxes.map(b=>CFG.classes[b[4]]))].join(', ');
    o.text='Test '+(i+1)+': '+k+' ('+t.boxes.length+')';$('ts').appendChild(o);});
}
$('cwv').onchange=$('chv').onchange=()=>{TPL=null;TST=null;results=[];draw();};
$('bd').onchange=()=>{TPL=null;TST=null;results=[];fillTests();draw();st('New board: photograph its TEMPLATE sheet first.');};
$('ts').onchange=()=>{TST=null;results=[];draw();};
$('mv').onchange=()=>draw();
$('bt').onclick=()=>{action='t';$('file').value='';$('file').click();};
$('bc').onclick=()=>{if(!TPL){st('Photograph the TEMPLATE sheet first (button 1).');return;}action='c';$('file').value='';$('file').click();};
$('sp').onclick=()=>{stop=true;};
$('rr').onclick=()=>{if(TPL&&TST&&!busy)runAll();};
$('file').onchange=async()=>{
  const f=$('file').files[0];if(!f)return;
  const what=action==='t'?'TEMPLATE':'TEST';
  try{
    st(what+': reading the photo...');
    const ph=await loadPhoto(f);
    const B=board();let fit;
    if($('direct').checked){
      // the image IS the board: scale it to the board's pixel size
      const kx=ph.w/B.w,ky=ph.h/B.h;
      fit={ok:Math.abs(Math.log(kx/ky))<0.03,H:[kx,0,0,0,ky,0,0,0,1],sm:small(ph,1400),
           note:'image used as the board ('+kx.toFixed(2)+' image px per board px)',
           msg:'the image shape does not match the board size '+B.w+' x '+B.h+'.'};
    }else{st(what+': looking for the corner squares...');fit=findSheet(ph,B);}
    ph.H=fit.H;ph.fit=fit;
    showDetection(ph,fit);
    log(what+' photo '+ph.w+'x'+ph.h+': '+fit.note);
    if(!fit.ok){st(what+' FAILED: '+fit.msg+' Retake the photo.');return;}
    if(action==='t'){
      if(B.custom){ph.levels=levels(ph,B);log('copper levels on the template photo: red '+ph.levels[0]+', green '+ph.levels[1]);}
      TPL=ph;TST=null;results=[];draw();st('Template OK ('+fit.note+'). Now the TEST sheet (button 2).');}
    else{TST=ph;results=[];runAll();}
  }catch(e){st(what+' FAILED: '+e);log(String(e&&e.stack||e));}
};

// ---- photo: full resolution, at most 16 MP (iOS canvas limit) ----
async function loadPhoto(file){
  const bmp=await createImageBitmap(file);
  let w=bmp.width,h=bmp.height;const k=Math.min(1,Math.sqrt(16.0e6/(w*h)));
  w=Math.floor(w*k);h=Math.floor(h*k);
  const c=document.createElement('canvas');c.width=w;c.height=h;
  const x=c.getContext('2d');x.drawImage(bmp,0,0,w,h);
  const d=x.getImageData(0,0,w,h).data;c.width=1;c.height=1;bmp.close&&bmp.close();
  return {w,h,d};
}
// darkness measure: max(R,G,B) -- black ink is dark in every channel,
// solder-mask green is not
function small(ph,maxSide){
  const s=Math.max(1,Math.ceil(Math.max(ph.w,ph.h)/maxSide));
  const w=Math.floor(ph.w/s),h=Math.floor(ph.h/s),g=new Uint8Array(w*h);
  const st=Math.max(1,s>>1);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    let m=0,n=0;for(let dy=0;dy<s;dy+=st)for(let dx=0;dx<s;dx+=st){
      const i=((y*s+dy)*ph.w+x*s+dx)*4;m+=Math.max(ph.d[i],ph.d[i+1],ph.d[i+2]);n++;}
    g[y*w+x]=m/n;}
  return {w,h,s,g};
}
function blobs(sm,thr){
  const {w,h,g}=sm,lab=new Int32Array(w*h).fill(-1),par=[];
  const find=a=>{while(par[a]!==a){par[a]=par[par[a]];a=par[a];}return a;};
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(g[i]>=thr)continue;
    const l=x>0?lab[i-1]:-1,u=y>0?lab[i-w]:-1;
    if(l<0&&u<0){lab[i]=par.length;par.push(par.length);}
    else if(l>=0&&u>=0){const a=find(l),b=find(u);lab[i]=Math.min(a,b);par[Math.max(a,b)]=Math.min(a,b);}
    else lab[i]=l>=0?l:u;}
  const B=new Map();
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(lab[i]<0)continue;const r=find(lab[i]);
    let b=B.get(r);if(!b){b={n:0,sx:0,sy:0,x0:x,x1:x,y0:y,y1:y};B.set(r,b);}
    b.n++;b.sx+=x;b.sy+=y;if(x<b.x0)b.x0=x;if(x>b.x1)b.x1=x;if(y<b.y0)b.y0=y;if(y>b.y1)b.y1=y;}
  return [...B.values()].map(b=>{const bw=b.x1-b.x0+1,bh=b.y1-b.y0+1;
    return {x:b.sx/b.n,y:b.sy/b.n,a:b.n,fill:b.n/(bw*bh),asp:bw/bh,side:Math.sqrt(b.n)};});
}
function pct(g,p){const h=new Uint32Array(256);for(const v of g)h[v]++;let c=0,t=p*g.length;for(let i=0;i<256;i++){c+=h[i];if(c>=t)return i;}return 255;}
function findSheet(ph,B){
  const sm=small(ph,1400),dark=pct(sm.g,0.002),paper=pct(sm.g,0.9);
  const thr=dark+0.35*(paper-dark);
  const all=blobs(sm,thr);
  const sq=all.filter(b=>b.a>=30&&b.fill>0.72&&b.asp>0.55&&b.asp<1.8).sort((a,b)=>b.a-a.a).slice(0,16);
  const spanW=B.w+2*B.off,spanH=B.h+2*B.off,fidR=B.fid/spanW;
  let best=null;
  const n=sq.length;
  for(let a=0;a<n;a++)for(let b=a+1;b<n;b++)for(let c=b+1;c<n;c++)for(let d=c+1;d<n;d++){
    const q=[sq[a],sq[b],sq[c],sq[d]],amax=Math.max(...q.map(o=>o.a)),amin=Math.min(...q.map(o=>o.a));
    if(amax>3*amin)continue;
    const cx=q.reduce((s,o)=>s+o.x,0)/4,cy=q.reduce((s,o)=>s+o.y,0)/4;
    q.sort((p,r)=>Math.atan2(p.y-cy,p.x-cx)-Math.atan2(r.y-cy,r.x-cx));
    const L=[0,1,2,3].map(i=>Math.hypot(q[(i+1)%4].x-q[i].x,q[(i+1)%4].y-q[i].y));
    if(Math.min(...L)<1)continue;
    let convex=true;for(let i=0;i<4;i++){const p=q[i],r=q[(i+1)%4],s=q[(i+2)%4];
      if((r.x-p.x)*(s.y-r.y)-(r.y-p.y)*(s.x-r.x)<=0)convex=false;}
    if(!convex)continue;
    const e1=(L[0]+L[2])/2,e2=(L[1]+L[3])/2,asp=e1/e2,want=spanW/spanH;
    const ea=Math.min(Math.abs(Math.log(asp/want)),Math.abs(Math.log(asp*want)));
    const side=q.reduce((s,o)=>s+o.side,0)/4,long=Math.max(e1,e2)*(spanW>=spanH?1:spanW/spanH);
    const es=Math.abs(Math.log(side/(long*fidR)));
    const eo=Math.abs(Math.log(L[0]/L[2]))+Math.abs(Math.log(L[1]/L[3]));
    if(ea>0.35||es>0.7||eo>0.8)continue;
    const score=ea+es+eo;
    if(!best||score<best.score)best={q,score,side};
  }
  if(!best)return {ok:false,msg:'the 4 corner squares were not found ('+sq.length+' square blobs).',note:'no corner squares',cands:sq,sm};
  // which corner is top-left: the small square beside it
  const q=best.q,mr=B.mark/B.fid;let tl=-1,dir=0,bm=1e9;
  for(let i=0;i<4;i++)for(const s of [1,3]){const nb=q[(i+s)%4];
    const len=Math.hypot(nb.x-q[i].x,nb.y-q[i].y);
    for(const span of [spanW,spanH]){const t=B.mdx/span,ex=q[i].x+t*(nb.x-q[i].x),ey=q[i].y+t*(nb.y-q[i].y);
      for(const o of all){if(o.fill<0.6)continue;const ar=o.a/(best.side*best.side);
        if(ar<mr*mr*0.35||ar>mr*mr*2.8)continue;const dd=Math.hypot(o.x-ex,o.y-ey);
        if(dd<0.6*best.side&&dd<bm){bm=dd;tl=i;dir=s;}}}}
  if(tl<0)return {ok:false,msg:'found 4 corner squares but not the small square beside the top-left one.',note:'no top-left marker',q,sm};
  const ord=[0,1,2,3].map(k=>q[(tl+(dir===1?k:4-k))%4]);   // TL, TR, BR, BL
  // the TL->TR edge must be the board width
  const wl=Math.hypot(ord[1].x-ord[0].x,ord[1].y-ord[0].y),hl=Math.hypot(ord[3].x-ord[0].x,ord[3].y-ord[0].y);
  if(Math.abs(spanW-spanH)>0.05*spanW&&Math.abs(Math.log((wl/hl)/(spanW/spanH)))>0.3)
    return {ok:false,msg:'the corner squares do not match board '+B.name+' (wrong board picked?).',note:'shape mismatch',q,sm};
  const pts=ord.map(o=>refine(ph,o.x*sm.s+(sm.s-1)/2,o.y*sm.s+(sm.s-1)/2,best.side*sm.s));
  const src=[[-B.off,-B.off],[B.w+B.off,-B.off],[B.w+B.off,B.h+B.off],[-B.off,B.h+B.off]];
  const H=homography(src,pts.map(p=>[p.x,p.y]));
  const pxPerBoard=(Math.hypot(pts[1].x-pts[0].x,pts[1].y-pts[0].y)+Math.hypot(pts[2].x-pts[3].x,pts[2].y-pts[3].y))/2/spanW;
  const note=pxPerBoard.toFixed(2)+' photo px per board px';
  if(pxPerBoard<0.75)return {ok:false,msg:'the sheet is too small in the photo ('+note+'): move closer or crop less.',note,q:ord,sm,H,pts};
  return {ok:true,q:ord,pts,H,sm,note:note+(pxPerBoard<0.95?' (low: move closer if results are poor)':'')};
}
// centroid of the dark pixels around a corner square, at full resolution
function refine(ph,x,y,side){
  const r=Math.round(side*0.85),x0=Math.max(0,Math.round(x-r)),x1=Math.min(ph.w-1,Math.round(x+r)),
        y0=Math.max(0,Math.round(y-r)),y1=Math.min(ph.h-1,Math.round(y+r));
  let lo=255,hi=0;
  for(let yy=y0;yy<=y1;yy++)for(let xx=x0;xx<=x1;xx++){const i=(yy*ph.w+xx)*4,v=Math.max(ph.d[i],ph.d[i+1],ph.d[i+2]);if(v<lo)lo=v;if(v>hi)hi=v;}
  const t=(lo+hi)/2;let n=0,sx=0,sy=0;
  for(let yy=y0;yy<=y1;yy++)for(let xx=x0;xx<=x1;xx++){const i=(yy*ph.w+xx)*4,v=Math.max(ph.d[i],ph.d[i+1],ph.d[i+2]);if(v<t){n++;sx+=xx;sy+=yy;}}
  return n>10?{x:sx/n,y:sy/n}:{x,y};
}
function homography(s,d){
  const A=[],b=[];
  for(let i=0;i<4;i++){const [x,y]=s[i],[u,v]=d[i];
    A.push([x,y,1,0,0,0,-u*x,-u*y]);b.push(u);A.push([0,0,0,x,y,1,-v*x,-v*y]);b.push(v);}
  for(let c=0;c<8;c++){let p=c;for(let r=c+1;r<8;r++)if(Math.abs(A[r][c])>Math.abs(A[p][c]))p=r;
    [A[c],A[p]]=[A[p],A[c]];[b[c],b[p]]=[b[p],b[c]];
    for(let r=0;r<8;r++){if(r===c)continue;const f=A[r][c]/A[c][c];for(let k=c;k<8;k++)A[r][k]-=f*A[c][k];b[r]-=f*b[c];}}
  const h=b.map((v,i)=>v/A[i][i]);h.push(1);return h;
}
// resample board pixels [bx0, bx0+n) x [by0, by0+m) at `step` into out (RGBA)
function warp(ph,bx0,by0,n,m,step,out,ox,ostride){
  const H=ph.H,d=ph.d,w=ph.w,hh=ph.h;
  for(let j=0;j<m;j++){const by=by0+j*step;
    for(let i=0;i<n;i++){const bx=bx0+i*step,z=H[6]*bx+H[7]*by+1,
      x=(H[0]*bx+H[1]*by+H[2])/z,y=(H[3]*bx+H[4]*by+H[5])/z,o=(j*ostride+ox+i)*4;
      if(x<0||y<0||x>=w-1||y>=hh-1){out[o]=out[o+1]=out[o+2]=255;out[o+3]=255;continue;}
      const x0=x|0,y0=y|0,ax=x-x0,ay=y-y0,p=(y0*w+x0)*4,q=p+w*4;
      for(let c=0;c<3;c++){const t=d[p+c]+ax*(d[p+4+c]-d[p+c]),u=d[q+c]+ax*(d[q+4+c]-d[q+c]);out[o+c]=t+ay*(u-t);}
      out[o+3]=255;}}
}
function showDetection(ph,fit){
  const c=$('dbg'),sm=fit.sm,k=Math.min(1,760/sm.w);c.width=Math.round(sm.w*k);c.height=Math.round(sm.h*k);
  const x=c.getContext('2d'),img=x.createImageData(sm.w,sm.h);
  for(let i=0;i<sm.g.length;i++){img.data[4*i]=img.data[4*i+1]=img.data[4*i+2]=sm.g[i];img.data[4*i+3]=255;}
  const t=document.createElement('canvas');t.width=sm.w;t.height=sm.h;t.getContext('2d').putImageData(img,0,0);
  x.drawImage(t,0,0,c.width,c.height);
  (fit.cands||[]).forEach(o=>{x.strokeStyle='#888';x.strokeRect((o.x-o.side/2)*k,(o.y-o.side/2)*k,o.side*k,o.side*k);});
  if(fit.q){x.lineWidth=3;x.strokeStyle=fit.ok?'#0c0':'#f80';x.beginPath();
    fit.q.forEach((o,i)=>i?x.lineTo(o.x*k,o.y*k):x.moveTo(o.x*k,o.y*k));x.closePath();x.stroke();
    x.fillStyle='#f00';x.font='bold 18px sans-serif';x.fillText('TL',fit.q[0].x*k+8,fit.q[0].y*k-8);}
}
// ---- custom board: copper levels by the training rule (data/binarize.py
// binarize_board): Otsu on red finds exposed metal, then Otsu on green over
// the rest finds copper under the solder mask ----
function otsu(h){let tot=0,sum=0;for(let i=0;i<256;i++){tot+=h[i];sum+=i*h[i];}
  let w0=0,s0=0,best=-1,bt=255;for(let t=0;t<256;t++){w0+=h[t];s0+=t*h[t];const w1=tot-w0;if(!w0||!w1)continue;
    const m0=s0/w0,m1=(sum-s0)/w1,v=w0*w1*(m0-m1)*(m0-m1);if(v>best){best=v;bt=t;}}return bt;}
function levels(ph,B){
  const step=Math.max(1,Math.round(Math.sqrt(B.w*B.h/1.5e6))),n=Math.floor(B.w/step),m=Math.floor(B.h/step);
  const px=new Uint8ClampedArray(n*m*4);warp(ph,0,0,n,m,step,px,0,n);
  const hr=new Float64Array(256);for(let i=0;i<n*m;i++)hr[px[4*i]]++;
  const tr=otsu(hr),hg=new Float64Array(256);for(let i=0;i<n*m;i++)if(px[4*i]<=tr)hg[px[4*i+1]]++;
  return [tr,otsu(hg)];
}
// ---- regions ----
async function runAll(){
  busy=true;stop=false;results=[];const B=board(),T=test(),W=CFG.warp,M=CFG.margin;
  document.querySelectorAll('button').forEach(b=>{if(b.id!=='sp')b.disabled=true;});
  const c=document.createElement('canvas');c.width=2*W;c.height=W;const x=c.getContext('2d');
  const t0=Date.now();
  for(let r=0;r<B.regions.length&&!stop;r++){
    const [x0,y0]=B.regions[r];
    st('Region '+(r+1)+' of '+B.regions.length+': cutting and sending...');
    const img=x.createImageData(2*W,W);
    warp(TPL,x0-M,y0-M,W,W,1,img.data,0,2*W);
    warp(TST,x0-M,y0-M,W,W,1,img.data,W,2*W);
    x.putImageData(img,0,0);
    const blob=await new Promise(res=>c.toBlob(res,'image/jpeg',0.92));
    let txt='',ok=false;
    for(let tries=0;tries<3&&!ok;tries++){
      try{st('Region '+(r+1)+' of '+B.regions.length+': chip is checking it...');
        const q=B.custom?('fb=99&ft=0&fr='+r+'&tr='+TPL.levels[0]+'&tg='+TPL.levels[1]+'&x0='+x0+'&y0='+y0):('fb='+$('bd').value+'&ft='+T+'&fr='+r);
        const resp=await fetch('/upload?board=0&action=f&'+q,{method:'POST',body:blob,headers:{'Content-Type':'image/jpeg'}});
        txt=await resp.text();ok=resp.ok&&txt.startsWith('OK');
        if(!ok&&/busy/.test(txt)){await new Promise(z=>setTimeout(z,1500));}else if(!ok)break;
      }catch(e){txt=String(e);await new Promise(z=>setTimeout(z,1500));}}
    const res=parse(txt,r);results.push(res);
    log('region '+r+' ('+x0+','+y0+'): '+(res.ok?((B.custom?'':'template '+res.tdiff.toFixed(1)+'% off stored, ')+'test '+res.diff.toFixed(1)+'% differ, '+res.ms.toFixed(0)+' ms'):'FAILED '+txt.trim()));
    draw();
  }
  st((stop?'Stopped':'Done')+': '+results.filter(r=>r.ok).length+' of '+B.regions.length+' regions in '+((Date.now()-t0)/1000).toFixed(0)+' s.');
  document.querySelectorAll('button').forEach(b=>b.disabled=false);busy=false;
}
function parse(txt,r){
  const o={r,ok:false,models:{}};
  for(const line of txt.split('\n')){const p=line.trim().split(/\s+/);
    if(p[0]==='OK')o.ok=true;
    else if(p[0]==='A'){o.tdiff=+p[1];o.diff=+p[2];}
    else if(p[0]==='T')o.ms=+p[1];
    else if(p[0]==='M'){const f=[],fp=[];for(let t=0;t<25;t++){f.push(parseInt(p[5].substr(2*t,2),16));fp.push(parseInt(p[6].substr(2*t,2),16));}
      o.models[p[1]]={gate:+p[2],run:+p[3],ms:+p[4],fired:f,fp,found:p[7]==='-'?[]:p[7].split(',').map(Number)};}}
  if(!o.ms)o.ms=0;return o;
}
function draw(){try{draw1();}catch(e){}}
function draw1(){
  const B=board(),T=B.tests[test()],c=$('res'),k=Math.min(760,B.w)/B.w;
  if(!TST){c.width=10;c.height=10;$('tb').innerHTML='';return;}
  c.width=Math.round(B.w*k);c.height=Math.round(B.h*k);
  const x=c.getContext('2d');
  if(!TST.preview){const img=x.createImageData(c.width,c.height);warp(TST,0,0,c.width,c.height,1/k,img.data,0,c.width);TST.preview=img;}
  x.putImageData(TST.preview,0,0);
  const key=CFG.models[+$('mv').value].key,S=CFG.stride,TS=CFG.tile;
  const found=new Set();
  for(const res of results){if(!res.ok)continue;const m=res.models[key];if(!m)continue;const [x0,y0]=B.regions[res.r];
    m.found.forEach(i=>found.add(i));
    for(let t=0;t<25;t++){if(!m.fired[t])continue;const tx=x0+(t%5)*S,ty=y0+((t/5)|0)*S;
      x.lineWidth=2;x.strokeStyle=B.custom?'#e0f':m.fp[t]?'#f80':'#08f';x.strokeRect(tx*k+1,ty*k+1,TS*k-2,TS*k-2);
      x.fillStyle=x.strokeStyle;x.font='11px sans-serif';
      x.fillText(CFG.classes.filter((_,c)=>m.fired[t]>>c&1).join(','),tx*k+3,ty*k+12);}
    x.strokeStyle='rgba(255,255,255,.5)';x.lineWidth=1;x.strokeRect(x0*k,y0*k,640*k,640*k);}
  T.boxes.forEach((b,i)=>{x.lineWidth=3;x.strokeStyle=found.has(i)?'#0a0':'#d00';
    x.strokeRect(b[0]*k-4,b[1]*k-4,(b[2]-b[0])*k+8,(b[3]-b[1])*k+8);});
  table();
}
function table(){
  const B=board(),T=B.tests[test()],done=results.filter(r=>r.ok);
  if(B.custom)return tableCustom(B,done);
  let h='<tr><th>model</th><th>defects found</th><th>false alarms</th><th>classifier ran on</th><th>chip ms</th></tr>';
  for(const m of CFG.models){const found=new Set(),fp=new Set();let run=0,ms=0;
    for(const res of done){const o=res.models[m.key];if(!o)continue;const [x0,y0]=B.regions[res.r];
      o.found.forEach(i=>found.add(i));run+=o.run;ms+=o.ms;
      for(let t=0;t<25;t++)for(let c=0;c<6;c++)if(o.fp[t]>>c&1)fp.add(((x0/CFG.stride)+t%5)+','+((y0/CFG.stride)+((t/5)|0))+','+c);}
    h+='<tr><td>'+m.key+'</td><td><b>'+found.size+' / '+T.boxes.length+'</b></td><td>'+fp.size+'</td><td>'+run+' / '+(25*done.length)+' tiles</td><td>'+ms.toFixed(0)+'</td></tr>';}
  const al=done.reduce((s,r)=>s+r.ms,0);
  h+='<tr><td colspan="5" style="font-size:12px;color:#555">'+done.length+' of '+B.regions.length+' regions checked, '+(al/1000).toFixed(1)+' s on the chip in total. A defect counts once if any region finds it; a false alarm counts once per (tile, class) of the global tile grid.</td></tr>';
  $('tb').innerHTML=h;
}
function tableCustom(B,done){
  let h='<tr><th>model</th><th>tiles flagged</th><th>(tile, class) detections</th><th>classifier ran on</th><th>chip ms</th></tr>';
  for(const m of CFG.models){const tiles=new Set(),det=new Set();let run=0,ms=0;
    for(const res of done){const o=res.models[m.key];if(!o)continue;const [x0,y0]=B.regions[res.r];run+=o.run;ms+=o.ms;
      for(let t=0;t<25;t++){if(!o.fired[t])continue;const k=((x0/CFG.stride)+t%5)+','+((y0/CFG.stride)+((t/5)|0));tiles.add(k);
        for(let c=0;c<6;c++)if(o.fired[t]>>c&1)det.add(k+','+CFG.classes[c]);}}
    h+='<tr><td>'+m.key+'</td><td><b>'+tiles.size+'</b></td><td>'+det.size+'</td><td>'+run+' / '+(25*done.length)+' tiles</td><td>'+ms.toFixed(0)+'</td></tr>';}
  h+='<tr><td colspan="5" style="font-size:12px;color:#555">Custom board: no labels, so these are what each model flags (purple boxes on the board), not recall. '+done.length+' of '+B.regions.length+' regions checked.</td></tr>';
  $('tb').innerHTML=h;
}
init().catch(e=>st('Could not load the board list: '+e));
</script></body></html>)HTML";

}  // namespace pcb::phone
