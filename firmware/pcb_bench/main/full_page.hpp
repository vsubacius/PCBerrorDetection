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

// Shared by /full and /demo: reading the photo, finding the corner squares,
// the homography, resampling, and parsing the chip's reply. Served as /fullcommon.js.
const char kFullCommonJs[] = R"JS(
const $=id=>document.getElementById(id);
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
// H for a sheet that shows only part of the board, starting at board pixel
// (x0, y0): H'(p) = H(p - (x0, y0)), normalized so its last entry is 1
function shiftH(H,x0,y0){
  const h=[H[0],H[1],H[2]-H[0]*x0-H[1]*y0,H[3],H[4],H[5]-H[3]*x0-H[4]*y0,H[6],H[7],1-H[6]*x0-H[7]*y0];
  return h.map(v=>v/h[8]);
}
// resample board pixels [bx0, bx0+n) x [by0, by0+m) at `step` into out (RGBA).
// F (optional, from align()): a smooth correction field for one region; board
// pixel p is then read from the photo at H(p + F(p)).
function warp(ph,bx0,by0,n,m,step,out,ox,ostride,F){
  const H=ph.H,d=ph.d,w=ph.w,hh=ph.h,G=F?F.g:0,C=F?F.c:1,P0=F?F.c/2:0;
  for(let j=0;j<m;j++){let by=by0+j*step,ay=0,yi=0;
    if(F){let fy=(by-F.y0-P0)/C;fy=fy<0?0:fy>G-1?G-1:fy;yi=Math.min(G-2,fy|0);ay=fy-yi;}
    for(let i=0;i<n;i++){let bx=bx0+i*step,qx=bx,qy=by;
      if(F){let fx=(bx-F.x0-P0)/C;fx=fx<0?0:fx>G-1?G-1:fx;const xi=Math.min(G-2,fx|0),ax=fx-xi,k=yi*G+xi;
        const w00=(1-ax)*(1-ay),w01=ax*(1-ay),w10=(1-ax)*ay,w11=ax*ay;
        qx+=w00*F.dx[k]+w01*F.dx[k+1]+w10*F.dx[k+G]+w11*F.dx[k+G+1];
        qy+=w00*F.dy[k]+w01*F.dy[k+1]+w10*F.dy[k+G]+w11*F.dy[k+G+1];}
      const z=H[6]*qx+H[7]*qy+1,
      x=(H[0]*qx+H[1]*qy+H[2])/z,y=(H[3]*qx+H[4]*qy+H[5])/z,o=(j*ostride+ox+i)*4;
      if(x<0||y<0||x>=w-1||y>=hh-1){out[o]=out[o+1]=out[o+2]=255;out[o+3]=255;continue;}
      const x0=x|0,y0=y|0,ax=x-x0,ay2=y-y0,p=(y0*w+x0)*4,q=p+w*4;
      for(let c=0;c<3;c++){const t=d[p+c]+ax*(d[p+4+c]-d[p+c]),u=d[q+c]+ax*(d[q+4+c]-d[q+c]);out[o+c]=t+ay2*(u-t);}
      out[o+3]=255;}}
}
// ---- per-region alignment ----
// The four corner squares pin the sheet only at its corners. A phone lens
// bends straight lines and paper is never quite flat, so inside the sheet
// the homography alone can be 10-30 board px off: more than the chip's
// +-6 px shift search, and the chip then sees hundreds of "differences".
// So before a region is sent, the page lines the photo up with a reference
// (the stored template of the board, or for a custom board the template
// photo): it binarizes the photo around the region, finds the best overall
// shift (search up to +-48 px), then the best shift of each of 4x4 blocks of
// 160 px (+-6 px more), fits a smooth (affine) field through the blocks it
// trusts, and resamples the region through that field.
const AL={R:64,G:4,C:160,far:48,near:6};
function binarize(px,N){
  const hr=new Float64Array(256);for(let i=0;i<N;i++)hr[px[4*i]]++;
  const tr=otsu(hr),hg=new Float64Array(256);for(let i=0;i<N;i++)if(px[4*i]<=tr)hg[px[4*i+1]]++;
  const tg=otsu(hg),b=new Uint8Array(N);
  for(let i=0;i<N;i++){const r=px[4*i];b[i]=(r>tr||(px[4*i+1]>tg))?0:1;}
  return b;
}
// the region plus AL.R px around it, binarized: from the photo ...
function photoWindow(ph,x0,y0){
  const R=AL.R,N=640+2*R,px=new Uint8ClampedArray(N*N*4);
  warp(ph,x0-R,y0-R,N,N,1,px,0,N);return binarize(px,N*N);
}
// ... or from the stored board (packed rows, 1 = no copper)
function storedWindow(S,x0,y0){
  const R=AL.R,N=640+2*R,b=new Uint8Array(N*N),rb=S.w>>3;
  for(let j=0;j<N;j++){const y=y0-R+j;if(y<0||y>=S.h)continue;
    for(let i=0;i<N;i++){const x=x0-R+i;if(x<0||x>=S.w)continue;b[j*N+i]=(S.bits[y*rb+(x>>3)]>>(7-(x&7)))&1;}}
  return b;
}
async function loadStored(bi,B){
  try{const r=await fetch('/fulltpl.bin?b='+bi);if(!r.ok)return null;
    const a=new Uint8Array(await r.arrayBuffer());return a.length>=(B.w>>3)*B.h?{w:B.w,h:B.h,bits:a}:null;}
  catch(e){return null;}
}
// XOR count of photo window P shifted by (sx,sy) against reference W over
// [x0,x1) x [y0,y1) (window coordinates), every `st` px
function xorScore(P,W,N,sx,sy,x0,x1,y0,y1,st){
  let m=0;const off=sy*N+sx;
  for(let y=y0;y<y1;y+=st){const o=y*N;for(let x=x0+o,e=x1+o;x<e;x+=st)m+=P[x+off]^W[x];}
  return m;
}
function align(ph,W,x0,y0){
  const R=AL.R,N=640+2*R,G=AL.G,C=AL.C,P=photoWindow(ph,x0,y0);
  // 1. the overall shift: coarse (4 px steps) then fine
  let best=Infinity,gx=0,gy=0;
  for(let sy=-AL.far;sy<=AL.far;sy+=4)for(let sx=-AL.far;sx<=AL.far;sx+=4){
    const m=xorScore(P,W,N,sx,sy,R,R+640,R,R+640,4);if(m<best){best=m;gx=sx;gy=sy;}}
  const cx=gx,cy=gy;best=Infinity;
  for(let sy=cy-3;sy<=cy+3;sy++)for(let sx=cx-3;sx<=cx+3;sx++){
    const m=xorScore(P,W,N,sx,sy,R,R+640,R,R+640,2);if(m<best){best=m;gx=sx;gy=sy;}}
  const lim=R-AL.near;gx=Math.max(-lim,Math.min(lim,gx));gy=Math.max(-lim,Math.min(lim,gy));
  // 2. each block: best shift near the overall one; trusted only if the
  // best is clearly better than shifts 3+ px away and not on the search edge
  const bl=[],F=AL.near,ns=(C/2)*(C/2);
  for(let by=0;by<G;by++)for(let bx=0;bx<G;bx++){
    const X0=R+bx*C,Y0=R+by*C,sc=[];let b=Infinity,bsx=0,bsy=0;
    for(let sy=-F;sy<=F;sy++)for(let sx=-F;sx<=F;sx++){
      const m=xorScore(P,W,N,gx+sx,gy+sy,X0,X0+C,Y0,Y0+C,2);sc.push([sx,sy,m]);if(m<b){b=m;bsx=sx;bsy=sy;}}
    let far=0,nf=0;for(const [sx,sy,m] of sc)if(Math.max(Math.abs(sx-bsx),Math.abs(sy-bsy))>=3){far+=m;nf++;}
    const contrast=(far/nf-b)/ns,edge=Math.abs(bsx)===F||Math.abs(bsy)===F;
    // sub-pixel: a parabola through the best score and its two neighbours
    const at=(u,v)=>sc[(v+F)*(2*F+1)+u+F][2],sub=(m,c,p)=>{const d=m-2*c+p;return d>0?Math.max(-0.5,Math.min(0.5,(m-p)/(2*d))):0;};
    const ux=edge?0:sub(at(bsx-1,bsy),b,at(bsx+1,bsy)),uy=edge?0:sub(at(bsx,bsy-1),b,at(bsx,bsy+1));
    bl.push({x:(bx+0.5)*C,y:(by+0.5)*C,dx:gx+bsx+ux,dy:gy+bsy+uy,ok:contrast>0.03&&!edge&&b/ns<0.25});}
  // 3. affine fit through trusted blocks, twice, dropping blocks > 2 px off
  const fit=use=>{const A=[[0,0,0],[0,0,0],[0,0,0]],bx=[0,0,0],by=[0,0,0];
    for(const k of use){const v=[1,(k.x-320)/320,(k.y-320)/320];
      for(let i=0;i<3;i++){bx[i]+=v[i]*k.dx;by[i]+=v[i]*k.dy;for(let j=0;j<3;j++)A[i][j]+=v[i]*v[j];}}
    const sol=(M,r)=>{const a=M.map((row,i)=>[...row,r[i]]);
      for(let c=0;c<3;c++){let p=c;for(let q=c+1;q<3;q++)if(Math.abs(a[q][c])>Math.abs(a[p][c]))p=q;[a[c],a[p]]=[a[p],a[c]];
        if(Math.abs(a[c][c])<1e-9)return null;for(let q=0;q<3;q++){if(q===c)continue;const f=a[q][c]/a[c][c];for(let k=c;k<4;k++)a[q][k]-=f*a[c][k];}}
      return a.map((row,i)=>row[3]/row[i]);};
    const ax=sol(A,bx),ay=sol(A,by);if(!ax||!ay)return null;
    return k=>{const v=[1,(k.x-320)/320,(k.y-320)/320];return [ax[0]+ax[1]*v[1]+ax[2]*v[2],ay[0]+ay[1]*v[1]+ay[2]*v[2]];};};
  let use=bl.filter(k=>k.ok),model=use.length>=4?fit(use):null;
  if(model){use=use.filter(k=>{const [px,py]=model(k);return Math.hypot(px-k.dx,py-k.dy)<=2;});model=use.length>=4?fit(use):null;}
  const dx=new Float32Array(G*G),dy=new Float32Array(G*G);
  bl.forEach((k,i)=>{if(model){const [px,py]=model(k);const inl=use.includes(k);dx[i]=inl?k.dx:px;dy[i]=inl?k.dy:py;}else{dx[i]=gx;dy[i]=gy;}});
  // how far off the photo is after alignment, for the log
  let after=0;for(const k of bl)after+=xorScore(P,W,N,Math.round(dx[bl.indexOf(k)]),Math.round(dy[bl.indexOf(k)]),R+k.x-C/2,R+k.x+C/2,R+k.y-C/2,R+k.y+C/2,2);
  return {x0,y0,g:G,c:C,dx,dy,gx,gy,trusted:use.length,offPct:100*after/(G*G*ns)};
}
function parse(txt,r){
  const o={r,ok:false,models:{}};
  for(const line of txt.split('\n')){const p=line.trim().split(/\s+/);
    if(p[0]==='OK')o.ok=true;
    else if(p[0]==='A'){o.tdiff=+p[1];o.diff=+p[2];}
    else if(p[0]==='T')o.ms=+p[1];
    else if(p[0]==='S'&&o.models[p[1]]){const m=o.models[p[1]],h=p[2]==='-'?'':p[2];let k=0;m.score=[];
      for(let t=0;t<25;t++){m.score.push([0,0,0,0,0,0]);for(let c=0;c<6;c++)if(m.fired[t]>>c&1){m.score[t][c]=k<h.length?parseInt(h.substr(k,2),16)/10:0;k+=2;}}}
    else if(p[0]==='M'){const f=[],fp=[];for(let t=0;t<25;t++){f.push(parseInt(p[5].substr(2*t,2),16));fp.push(parseInt(p[6].substr(2*t,2),16));}
      o.models[p[1]]={gate:+p[2],run:+p[3],ms:+p[4],fired:f,fp,found:p[7]==='-'?[]:p[7].split(',').map(Number)};}}
  if(!o.ms)o.ms=0;return o;
}
// ---- custom board: copper levels by the training rule (data/binarize.py
// binarize_board): Otsu on red finds exposed metal, then Otsu on green over
// the rest finds copper under the solder mask ----
function otsu(h){let tot=0,sum=0;for(let i=0;i<256;i++){tot+=h[i];sum+=i*h[i];}
  let w0=0,s0=0,best=-1,bt=255;for(let t=0;t<256;t++){w0+=h[t];s0+=t*h[t];const w1=tot-w0;if(!w0||!w1)continue;
    const m0=s0/w0,m1=(sum-s0)/w1,v=w0*w1*(m0-m1)*(m0-m1);if(v>best){best=v;bt=t;}}return bt;}
function levels(ph,B,x0,y0){
  const step=Math.max(1,Math.round(Math.sqrt(B.w*B.h/1.5e6))),n=Math.floor(B.w/step),m=Math.floor(B.h/step);
  const px=new Uint8ClampedArray(n*m*4);warp(ph,x0||0,y0||0,n,m,step,px,0,n);
  const hr=new Float64Array(256);for(let i=0;i<n*m;i++)hr[px[4*i]]++;
  const tr=otsu(hr),hg=new Float64Array(256);for(let i=0;i<n*m;i++)if(px[4*i]<=tr)hg[px[4*i+1]]++;
  return [tr,otsu(hg)];
}
// Exposure and light differ between the TEMPLATE and TEST photos (the phone
// sets exposure and white balance per shot, a lamp or shadow moves). The test
// half of a region is the template half plus a few small defects, so its
// colour histograms should match: map each channel of the test half onto the
// template half's (histogram matching). Done per quarter of the region and
// blended, so light that changes across the region is matched too.
function matchColors(d,W){
  const Q=2,cell=W/Q,luts=[];
  for(let qy=0;qy<Q;qy++)for(let qx=0;qx<Q;qx++){const L=[];
    for(let c=0;c<3;c++){const ht=new Float64Array(256),hs=new Float64Array(256);
      for(let y=Math.floor(qy*cell);y<Math.floor((qy+1)*cell);y++)for(let x=Math.floor(qx*cell);x<Math.floor((qx+1)*cell);x++){
        const o=(y*2*W+x)*4;ht[d[o+c]]++;hs[d[o+4*W+c]]++;}
      for(let i=1;i<256;i++){ht[i]+=ht[i-1];hs[i]+=hs[i-1];}
      const lut=new Uint8Array(256);let j=0;
      for(let i=0;i<256;i++){const p=hs[i]/hs[255]*ht[255];while(j<255&&ht[j]<p)j++;lut[i]=j;}
      L.push(lut);}
    luts.push(L);}
  for(let y=0;y<W;y++){let fy=(y+0.5)/cell-0.5;fy=Math.max(0,Math.min(Q-1,fy));const y0=Math.min(Q-2,Math.floor(fy)),ay=fy-y0;
    for(let x=0;x<W;x++){let fx=(x+0.5)/cell-0.5;fx=Math.max(0,Math.min(Q-1,fx));const x0=Math.min(Q-2,Math.floor(fx)),ax=fx-x0;
      const o=(y*2*W+W+x)*4,a=luts[y0*Q+x0],b=luts[y0*Q+x0+1],c2=luts[(y0+1)*Q+x0],e=luts[(y0+1)*Q+x0+1];
      for(let c=0;c<3;c++){const v=d[o+c];
        d[o+c]=(1-ay)*((1-ax)*a[c][v]+ax*b[c][v])+ay*((1-ax)*c2[c][v]+ax*e[c][v]);}}}
}
)JS";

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
<a href="/">&larr; single-sheet page</a> &middot; <a href="/demo">simple demo page</a>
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
<script src="/fullcommon.js"></script>
<script>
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
// ---- regions ----
async function runAll(){
  busy=true;stop=false;results=[];const B=board(),T=test(),W=CFG.warp,M=CFG.margin;
  document.querySelectorAll('button').forEach(b=>{if(b.id!=='sp')b.disabled=true;});
  st('Loading the stored board...');
  const S=B.custom?null:await loadStored($('bd').value,B);
  const c=document.createElement('canvas');c.width=2*W;c.height=W;const x=c.getContext('2d');
  const t0=Date.now();
  for(let r=0;r<B.regions.length&&!stop;r++){
    const [x0,y0]=B.regions[r];
    st('Region '+(r+1)+' of '+B.regions.length+': cutting and sending...');
    st('Region '+(r+1)+' of '+B.regions.length+': lining up the photos...');await new Promise(z=>setTimeout(z,0));
    const ref=S?storedWindow(S,x0,y0):photoWindow(TPL,x0,y0),key=(S?'s':'p')+r;
    TPL.al=TPL.al||{};
    const ft=S?(TPL.al[key]=TPL.al[key]||align(TPL,ref,x0,y0)):null,fs=align(TST,ref,x0,y0);
    const img=x.createImageData(2*W,W);
    warp(TPL,x0-M,y0-M,W,W,1,img.data,0,2*W,ft);
    warp(TST,x0-M,y0-M,W,W,1,img.data,W,2*W,fs);matchColors(img.data,W);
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
    const al=f=>f?('('+f.gx+','+f.gy+') '+f.trusted+'/16 '+f.offPct.toFixed(1)+'%'):'-';
    log('region '+r+' aligned: template '+al(ft)+', test '+al(fs));
    log('region '+r+' ('+x0+','+y0+'): '+(res.ok?((B.custom?'':'template '+res.tdiff.toFixed(1)+'% off stored, ')+'test '+res.diff.toFixed(1)+'% differ, '+res.ms.toFixed(0)+' ms'):'FAILED '+txt.trim()));
    draw();
  }
  st((stop?'Stopped':'Done')+': '+results.filter(r=>r.ok).length+' of '+B.regions.length+' regions in '+((Date.now()-t0)/1000).toFixed(0)+' s.');
  document.querySelectorAll('button').forEach(b=>b.disabled=false);busy=false;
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

// The demo page (/demo): board 06 only, two buttons, one answer. No board or
// test-sheet choice: the chip checks the regions without labels, and the page
// counts what our system (gate + defect-aware KD student, input C) found.
const char kDemoPage[] = R"HTML(<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PCB defect check</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;margin:16px;max-width:760px;color:#111}
h1{font-size:22px;margin:0 0 4px}
.sub{color:#666;font-size:14px;margin-bottom:12px}
button{font-size:19px;padding:15px;width:100%;margin:6px 0;border-radius:12px;border:0;color:#fff}
#bt{background:#2b4f8a}#bc{background:#1d6b3a}
button:disabled{opacity:.45}
#st{font-size:16px;margin:10px 0;min-height:22px}
.bar{height:8px;background:#e5e5e5;border-radius:4px;overflow:hidden;margin:4px 0 12px}
.bar>div{height:100%;width:0;background:#1d6b3a;transition:width .3s}
.big{font-size:44px;font-weight:700;margin:8px 0 0}
.big.ok{color:#1d8a3a}.big.bad{color:#c0392b}
#types{font-size:18px;margin:4px 0 10px}
canvas{width:100%;border-radius:10px;background:#eee;margin:6px 0}
.small{font-size:13px;color:#666}
</style></head><body>
<h1>PCB defect check</h1>
<div class="sub">Board 06 &middot; ESP32-S3</div>
<select id="md" style="font-size:17px;padding:10px;width:100%;margin:4px 0;border-radius:10px"></select>
<select id="cap" style="font-size:15px;padding:8px;width:100%;margin:4px 0;border-radius:10px"></select>
<button id="bt">1. Photo of the TEMPLATE board</button>
<button id="bc" disabled>2. Photo of the TEST board</button>
<input type="file" id="file" accept="image/*" style="display:none">
<div id="st">Photograph the template sheet: the whole sheet, all 4 corner squares in view.</div>
<div class="bar"><div id="pb"></div></div>
<div id="big" class="big"></div>
<div id="types"></div>
<div id="capnote" style="font-size:15px;color:#8a5a00;margin:2px 0 6px"></div>
<canvas id="res" height="10"></canvas>
<div id="info" class="small"></div>
<script src="/fullcommon.js"></script>
<script>
let CFG=null,B=null,BI=0,TPL=null,TST=null,S=null,FLD=[],busy=false,action='t',SEC=-1;
// Sections: one 640 x 640 region of board 06, printed on its own (about
// 70 mm wide) by make_fullboard.py --sections. Must match those prints.
const SECTIONS=[12,8];
// Demo cap (off by default): the person says which test sheet is under the
// phone, and the page shows only the N most confident detections, N = that
// sheet's known number of defects in view. The page says so in plain words
// and still reports the uncapped count; the chip gets the sheet number, so
// its log (full_region.csv) scores every raw firing against the labels.
function inView(box){const V=view();return box[0]>=V.x0&&box[2]<=V.x0+V.w&&box[1]>=V.y0&&box[3]<=V.y0+V.h;}
function fillCap(){
  const c=$('cap'),old=c.value;c.innerHTML='';c.add(new Option('Show every detection (no cap)','-1'));
  B.tests.forEach((t,k)=>{const n=t.boxes.filter(inView).length,kinds=[...new Set(t.boxes.filter(inView).map(b=>CFG.classes[b[4]].replace('_',' ')))];
    c.add(new Option('Demo cap: test sheet '+(k+1)+' ('+(n?n+' x '+kinds.join(', '):'no defects here')+')',String(k)));});
  if([...c.options].some(o=>o.value===old))c.value=old;
}
function capN(){const k=+$('cap').value;return k<0?-1:B.tests[k].boxes.filter(inView).length;}
// what the photos show: the whole board, or one section of it
function view(){
  if(SEC<0)return {B,regs:B.regions.map((_,i)=>i),x0:0,y0:0,w:B.pw||B.w,h:B.ph||B.h};
  const [x0,y0]=B.regions[SEC];
  return {B:Object.assign({},B,{w:640,h:640,name:B.name+' section '+SEC}),regs:[SEC],x0,y0,w:640,h:640};
}
const st=s=>{$('st').textContent=s;},prog=f=>{$('pb').style.width=(100*f)+'%';};
async function init(){
  CFG=await (await fetch('/fullboard.json')).json();
  BI=CFG.boards.findIndex(b=>b.name==='06');if(BI<0)BI=0;B=CFG.boards[BI];
  const md=$('md');md.add(new Option('Whole board (full-board print)','-1'));
  for(const r of SECTIONS)if(r<B.regions.length)md.add(new Option('Section '+r+' only (section '+r+' print, about 70 mm)',String(r)));
  fillCap();
  md.onchange=()=>{if(busy)return;SEC=+md.value;fillCap();TPL=null;TST=null;clear();prog(0);buttons(true);
    st(SEC<0?'Photograph the template sheet: the whole sheet, all 4 corner squares in view.':
      'Photograph the SECTION '+SEC+' template sheet: all 4 corner squares in view.');};
}
$('bt').onclick=()=>{if(busy)return;action='t';$('file').value='';$('file').click();};
$('bc').onclick=()=>{if(busy||!TPL)return;action='c';$('file').value='';$('file').click();};
$('file').onchange=async()=>{
  const f=$('file').files[0];if(!f)return;
  const what=action==='t'?'Template':'Test';
  try{
    st(what+' photo: finding the board...');prog(0);
    const V=view(),ph=await loadPhoto(f);const fit=findSheet(ph,V.B);
    if(!fit.ok){st(what+' photo not usable: '+fit.msg+' Please retake it.');return;}
    ph.H=SEC<0?fit.H:shiftH(fit.H,V.x0,V.y0);
    if(action==='t'){ph.levels=levels(ph,V.B,V.x0,V.y0);TPL=ph;$('bc').disabled=false;clear();st('Template stored. Now photograph the test board.');}
    else{TST=ph;await run();}
  }catch(e){st('Something went wrong: '+e+'. Please retake the photo.');busy=false;buttons(true);}
};
function buttons(on){$('bt').disabled=!on;$('bc').disabled=!on||!TPL;}
function clear(){$('big').textContent='';$('capnote').textContent='';$('types').textContent='';$('info').textContent='';const c=$('res');c.width=10;c.height=10;}
async function run(){
  busy=true;buttons(false);clear();
  const W=CFG.warp,M=CFG.margin,c=document.createElement('canvas');c.width=2*W;c.height=W;
  const x=c.getContext('2d'),t0=Date.now(),res=[];
  st('Loading the stored board...');
  S=S||await loadStored(BI,B);FLD=[];
  const V=view();
  for(let i=0;i<V.regs.length;i++){
    const r=V.regs[i],[x0,y0]=B.regions[r];
    st('Checking the board on the chip... part '+(i+1)+' of '+V.regs.length);
    await new Promise(z=>setTimeout(z,0));
    const ref=S?storedWindow(S,x0,y0):photoWindow(TPL,x0,y0),key=(S?'s':'p')+r;
    TPL.al=TPL.al||{};
    const ft=S?(TPL.al[key]=TPL.al[key]||align(TPL,ref,x0,y0)):null,fs=align(TST,ref,x0,y0);
    FLD[r]={t:ft,s:fs};
    const img=x.createImageData(2*W,W);
    warp(TPL,x0-M,y0-M,W,W,1,img.data,0,2*W,ft);warp(TST,x0-M,y0-M,W,W,1,img.data,W,2*W,fs);matchColors(img.data,W);
    x.putImageData(img,0,0);
    const blob=await new Promise(z=>c.toBlob(z,'image/jpeg',0.92));
    let txt='',ok=false;
    for(let k=0;k<3&&!ok;k++){try{
      const rp=await fetch('/upload?board=0&action=f&fb='+BI+'&ft='+$('cap').value+'&fr='+r,{method:'POST',body:blob,headers:{'Content-Type':'image/jpeg'}});
      txt=await rp.text();ok=rp.ok&&txt.startsWith('OK');}catch(e){txt=String(e);}
      if(!ok)await new Promise(z=>setTimeout(z,1500));}
    res.push(parse(txt,r));prog((i+1)/V.regs.length);
  }
  prog(1);show(res,(Date.now()-t0)/1000);busy=false;buttons(true);
}
// One defect = neighbouring tiles that fired the same class (a defect in the
// 40 px overlap of two tiles fires both).
function defects(res){
  const key=CFG.models[0].key,items=[];let run=0,regions=0,bad=0;
  for(const o of res){if(!o.ok)continue;regions++;const m=o.models[key];if(!m)continue;run+=m.run;
    // a part whose two photos still differ in more than 8 % of pixels after
    // alignment is a photo problem (light, blur, glare), not defects
    if(o.diff>8){bad++;continue;}
    const [x0,y0]=B.regions[o.r];
    for(let t=0;t<25;t++)for(let c=0;c<6;c++)if(m.fired[t]>>c&1){
      const gx=x0/CFG.stride+t%5,gy=y0/CFG.stride+((t/5)|0);
      const sc=m.score?m.score[t][c]:0,same=items.find(i=>i.gx===gx&&i.gy===gy&&i.c===c);
      if(same)same.s=Math.max(same.s,sc);else items.push({gx,gy,c,r:o.r,s:sc});}}
  // Where exactly is each defect? In every fired tile, compare the two photos
  // (same copper rule and levels as the chip, best small shift) and keep the
  // largest difference blob. Blobs of the same class that touch are one
  // defect, so a defect seen by 2-4 overlapping tiles counts once, and two
  // defects in neighbouring tiles count twice.
  const S=CFG.stride,T=CFG.tile,blobsOut=[],loose=[];
  for(const it of items){const bb=diffBlob(it.gx*S,it.gy*S,it.r);if(bb)blobsOut.push({c:it.c,box:bb,s:it.s});else loose.push(it);}
  const near=(p,q)=>p[0]<=q[2]+6&&q[0]<=p[2]+6&&p[1]<=q[3]+6&&q[1]<=p[3]+6;
  const groups=[];
  for(const o of blobsOut){const g=groups.find(h=>h.c===o.c&&near(h.box,o.box));
    if(g){g.box=[Math.min(g.box[0],o.box[0]),Math.min(g.box[1],o.box[1]),Math.max(g.box[2],o.box[2]),Math.max(g.box[3],o.box[3])];g.s=Math.max(g.s,o.s);}
    else groups.push({c:o.c,box:o.box.slice(),s:o.s});}
  // A tile a model fired on where the two photos show no solid difference
  // is not counted: on photos that is edge noise, not a defect (loose.length
  // of them, shown in the small print).
  const out=groups.map(g=>{const box=g.box.slice();
    for(const [p,q] of [[0,2],[1,3]])if(box[q]-box[p]<70){const m=(box[p]+box[q])/2;box[p]=m-35;box[q]=m+35;}
    else{box[p]-=12;box[q]+=12;}
    return {c:g.c,box,s:g.s};});
  // demo cap: keep the N most confident
  const all=out.length,N=capN();
  const list=N<0?out:out.slice().sort((a,b)=>b.s-a.s).slice(0,N);
  return {list,all,N,run,regions,bad,loose:loose.length};
}
// Largest difference blob of the tile at board (bx, by), in board pixels, or
// null. Both photos are read through region r's alignment fields.
function diffBlob(bx,by,r){
  const T=CFG.tile,R=4,N=T+2*R,L=TPL.levels,F=FLD[r]||{};
  const a=new Uint8ClampedArray(T*T*4),b=new Uint8ClampedArray(N*N*4);
  warp(TPL,bx,by,T,T,1,a,0,T,F.t);warp(TST,bx-R,by-R,N,N,1,b,0,N,F.s);
  const bin=(d,i)=>{const r=d[4*i],g=d[4*i+1];return (r>L[0]||(g>L[1]&&r<=L[0]))?0:1;};
  const A=new Uint8Array(T*T),Bm=new Uint8Array(N*N);
  for(let i=0;i<T*T;i++)A[i]=bin(a,i);for(let i=0;i<N*N;i++)Bm[i]=bin(b,i);
  let best=1e9,sx=0,sy=0;
  for(let dy=-R;dy<=R;dy++)for(let dx=-R;dx<=R;dx++){let m=0;
    for(let y=0;y<T;y+=2){const o=(y+R+dy)*N+R+dx;for(let x=0;x<T;x+=2)m+=A[y*T+x]^Bm[o+x];}
    if(m<best){best=m;sx=dx;sy=dy;}}
  const X=new Uint8Array(T*T);
  for(let y=0;y<T;y++){const o=(y+R+sy)*N+R+sx;for(let x=0;x<T;x++)X[y*T+x]=A[y*T+x]^Bm[o+x];}
  // 5x5 erosion, as the chip's photo noise filter: the 1-3 px outline that
  // blur and exposure leave along every copper edge goes away, solid
  // differences (real defects) keep a core
  const E=new Uint8Array(T*T);
  for(let y=2;y<T-2;y++)for(let x=2;x<T-2;x++){let k=1;
    for(let v=-2;v<=2&&k;v++)for(let u=-2;u<=2;u++)if(!X[(y+v)*T+x+u]){k=0;break;}E[y*T+x]=k;}
  const lab=new Int32Array(T*T).fill(-1);let bestN=0,bb=null;
  for(let i=0;i<T*T;i++){if(!E[i]||lab[i]>=0)continue;const st=[i];lab[i]=i;let n=0,x0=T,y0=T,x1=0,y1=0;
    while(st.length){const j=st.pop(),x=j%T,y=(j/T)|0;n++;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
      for(const k of [j-1,j+1,j-T,j+T]){if(k<0||k>=T*T||lab[k]>=0||!E[k])continue;if(Math.abs((k%T)-x)>1)continue;lab[k]=i;st.push(k);}}
    if(n>bestN){bestN=n;bb=[bx+x0-2,by+y0-2,bx+x1+3,by+y1+3];}}
  return bestN>=6?bb:null;
}
function show(res,secs){
  const V=view(),d=defects(res),n=d.list.length,c=$('res'),PW=V.w,PH=V.h,k=Math.min(760,PW)/PW;
  if(d.regions<V.regs.length){st('Only '+d.regions+' of '+V.regs.length+' parts were checked (connection problem): press 2 to try again.');}
  else if(d.bad)st('Done, but '+d.bad+' of '+d.regions+' parts of the board did not match the template photo (light, glare or blur) and were left out. Retake both photos in even light for a full result.');
  else st('Done.');
  $('big').textContent=n===0?'No defects found':n+(n===1?' defect found':' defects found');
  $('big').className='big '+(n?'bad':'ok');
  const per={};d.list.forEach(o=>{const name=CFG.classes[o.c].replace('_',' ');per[name]=(per[name]||0)+1;});
  $('types').textContent=Object.entries(per).map(([a,b])=>a+(b>1?' ×'+b:'')).join(',  ');
  c.width=Math.round(PW*k);c.height=Math.round(PH*k);const x=c.getContext('2d');
  const img=x.createImageData(c.width,c.height);warp(TST,V.x0,V.y0,c.width,c.height,1/k,img.data,0,c.width);x.putImageData(img,0,0);
  d.list.forEach((o,i)=>{const [a,b,e,f]=[o.box[0]-V.x0,o.box[1]-V.y0,o.box[2]-V.x0,o.box[3]-V.y0];x.lineWidth=3;x.strokeStyle='#ff2d2d';
    x.strokeRect(a*k,b*k,(e-a)*k,(f-b)*k);x.font='bold 13px sans-serif';
    const label=(i+1)+' '+CFG.classes[o.c].replace('_',' ');const w=x.measureText(label).width+6;
    x.fillStyle='#ff2d2d';x.fillRect(a*k,Math.max(0,b*k-17),w,17);x.fillStyle='#fff';x.fillText(label,a*k+3,Math.max(13,b*k-4));});
  const total=25*d.regions;
  $('info').textContent='Checked in '+secs.toFixed(0)+' s. The gate skipped '+(total-d.run)+' of '+total+
    ' tiles as matching the template; the int8 classifier ran on '+d.run+'.'+
    (d.loose?' '+d.loose+' firings with no solid difference between the photos were not counted.':'');
  $('capnote').textContent=d.N<0?'':'Demo cap ON: only the '+d.N+' most confident detections are shown (N = the known number of defects on test sheet '+(+$('cap').value+1)+'). Without the cap the model reported '+d.all+'.';
  console.log('demo: raw detections '+d.all+', shown '+n+(d.N>=0?' (cap '+d.N+')':''));
}
init().catch(e=>st('Could not reach the chip: '+e));
</script></body></html>)HTML";

}  // namespace pcb::phone
