/* One connected nominal rink, projected by a physically consistent pinhole camera. */
window.CalibrationTemplate=(()=>{
 const defaults=panel=>({camera_x_m:0,distance_m:panel==='left'?15:60,height_m:panel==='left'?5:7,focal_px:panel==='left'?2000:5000,yaw_deg:0,pitch_deg:0,roll_deg:0});
 const norm=a=>Math.hypot(...a),unit=a=>a.map(x=>x/norm(a)),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 const mul=(A,B)=>A.map(row=>B[0].map((_,j)=>row.reduce((s,x,k)=>s+x*B[k][j],0)));
 function fromRecord(record,panel){
  if(record.template_parameters)return {...record.template_parameters};
  const model=record.camera_model;if(!model)throw Error('This older mapping has no physical camera. Start a new template alignment to edit it.');
  const C=model.camera_centre_m,f=model.focal_native_px,cx=panel==='left'?480:1440,P=model.projection_xyz_up_to_normalized_source;
  const R=[P[0].slice(0,3).map((x,j)=>(3*x-cx*P[2][j])/f),P[1].slice(0,3).map((x,j)=>(3*x-540*P[2][j])/f),P[2].slice(0,3)];
  const forward=unit(C.map(x=>-x)),right=unit([C[1],-C[0],0]),base=[right,cross(right,forward),forward],Q=mul(R,base[0].map((_,i)=>base.map(row=>row[i])));
  return {camera_x_m:C[0],distance_m:C[1],height_m:C[2],focal_px:f,yaw_deg:Math.atan2(-Q[2][0],Q[2][2])*180/Math.PI,pitch_deg:Math.asin(Math.max(-1,Math.min(1,Q[2][1])))*180/Math.PI,roll_deg:Math.atan2(-Q[0][1],Q[1][1])*180/Math.PI};
 }
 function camera(p,panel){
  const C=[p.camera_x_m,p.distance_m,p.height_m],forward=unit(C.map(v=>-v)),right=unit([C[1],-C[0],0]);let R=[right,cross(right,forward),forward];
  for(const [axis,key] of [['y','yaw_deg'],['x','pitch_deg'],['z','roll_deg']]){const a=p[key]*Math.PI/180,c=Math.cos(a),s=Math.sin(a),Q=axis==='x'?[[1,0,0],[0,c,-s],[0,s,c]]:axis==='y'?[[c,0,s],[0,1,0],[-s,0,c]]:[[c,-s,0],[s,c,0],[0,0,1]];R=mul(Q,R)}
  return world=>{const q=R.map(row=>row.reduce((sum,x,i)=>sum+x*(world[i]-C[i]),0));if(q[2]<=.0001)return null;return [(p.focal_px*q[0]/q[2]+(panel==='left'?480:1440))/1920,(p.focal_px*q[1]/q[2]+540)/1080]};
 }
 function lines(p,panel){const project=camera(p,panel),result=[],sign=panel==='left'?-1:1;
  for(const r of [1.829,1.219,.610])result.push(Array.from({length:181},(_,i)=>{const a=i*2*Math.PI/180;return project([r*Math.cos(a),r*Math.sin(a),0])}));
  for(const [a,b] of [[[-3,0,0],[3,0,0]],[[0,-sign*2,0],[0,sign*14,0]],[[-3,sign*6.401,0],[3,sign*6.401,0]]])result.push(Array.from({length:101},(_,i)=>project(a.map((v,j)=>v+(b[j]-v)*i/100))));
  return result;
 }
 const bounds={camera_x_m:[-30,30],distance_m:[2,150],height_m:[.5,30],focal_px:[200,50000],yaw_deg:[-45,45],pitch_deg:[-45,45],roll_deg:[-180,180]};
 const wrapDeg=d=>((d+180)%360+360)%360-180;
 const clamp=p=>Object.fromEntries(Object.entries(p).map(([k,v])=>[k,Math.max(bounds[k][0],Math.min(bounds[k][1],v))]));
 const pixel=(p,panel,q)=>{const v=camera(p,panel)(q);return v&&[v[0]*1920,v[1]*1080]};
 const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
 function solvePair(initial,keys,target,evaluate){
  let p={...initial},best=p,value=evaluate(p),cost=value?distance(value,target):Infinity;
  if(!value)return p;
  for(let iteration=0;iteration<10&&cost>.02;iteration++){
   const columns=keys.map(key=>{const step=Math.max(1,Math.abs(p[key]))*.0001,q={...p,[key]:p[key]+step},v=evaluate(q);return v&&[(v[0]-value[0])/step,(v[1]-value[1])/step]});
   if(columns.some(c=>!c))break;
   const [[a,c],[b,d]]=columns,det=a*d-b*c;if(Math.abs(det)<1e-12)break;
   const x=target[0]-value[0],y=target[1]-value[1],delta=[(d*x-b*y)/det,(-c*x+a*y)/det];let improved=false;
   for(const fraction of [1,.5,.25,.125,.0625]){const q=clamp({...p,[keys[0]]:p[keys[0]]+delta[0]*fraction,[keys[1]]:p[keys[1]]+delta[1]*fraction}),v=evaluate(q),next=v?distance(v,target):Infinity;if(next<cost){p=q;best=q;value=v;cost=next;improved=true;break}}
   if(!improved)break;
  }
  return best;
 }
 function pinCentre(p,panel,target){return solvePair(p,['yaw_deg','pitch_deg'],target,q=>pixel(q,panel,[0,0,0]))}
 function width(p,panel){const a=pixel(p,panel,[-1.829,0,0]),b=pixel(p,panel,[1.829,0,0]);return a&&b?distance(a,b):null}
 function anchor(p,panel,centre,diameter){
  p=pinCentre(p,panel,centre);
  for(let i=0;i<4;i++){const w=width(p,panel);if(!w)break;p=clamp({...p,focal_px:p.focal_px*diameter/w});p=pinCentre(p,panel,centre)}
  return p;
 }
 function handles(p,panel){
  const sign=panel==='left'?-1:1,tee=pixel(p,panel,[0,0,0]);
  const definitions=[['move','Move',[0,0,0]],['size-left','Size',[-1.829,0,0]],['size-right','Size',[1.829,0,0]],['shape-play','Perspective',[0,sign*1.829,0]],['shape-back','Perspective',[0,-sign*1.829,0]],['far','Far line',[0,sign*6.401,0]]];
  const result=definitions.map(([id,label,world])=>({id,label,world,pixel:pixel(p,panel,world)})).filter(h=>h.pixel);
  if(tee){const ring=result.filter(h=>h.id.startsWith('shape')).map(h=>Math.abs(h.pixel[1]-tee[1])),length=Math.max(90,...ring)+65,angle=p.roll_deg*Math.PI/180;result.push({id:'rotate',label:'Rotate',pixel:[tee[0]+Math.sin(angle)*length,tee[1]-Math.cos(angle)*length]})}
  return result;
 }
 function edit(original,panel,id,target){
  if(id==='far')throw Error('Use the constrained hog-line edit endpoint; the house must be protected.');
  const centre=pixel(original,panel,[0,0,0]),sign=panel==='left'?-1:1;let p={...original};
  if(id==='move')p=pinCentre(p,panel,target);
  else if(id==='rotate'){
   const start=handles(original,panel).find(h=>h.id===id).pixel,a=Math.atan2(start[1]-centre[1],start[0]-centre[0]),b=Math.atan2(target[1]-centre[1],target[0]-centre[0]);
   const turn=Math.atan2(Math.sin(b-a),Math.cos(b-a));p=pinCentre(clamp({...p,roll_deg:wrapDeg(p.roll_deg+turn*180/Math.PI)}),panel,centre);
  }else if(id.startsWith('size')){
   const world=[id==='size-left'?-1.829:1.829,0,0],wanted=Math.max(5,distance(target,centre));
   for(let i=0;i<8;i++){const point=pixel(p,panel,world);if(!point)break;p=pinCentre(clamp({...p,focal_px:p.focal_px*wanted/distance(point,centre)}),panel,centre)}
  }else{
   const diameter=width(original,panel),world=id==='far'?[0,sign*6.401,0]:[0,(id==='shape-play'?sign:-sign)*1.829,0],keys=id==='far'?['distance_m','camera_x_m']:['height_m','camera_x_m'];
   const evaluate=q=>pixel(anchor(q,panel,centre,diameter),panel,world);
   p=anchor(solvePair(p,keys,target,evaluate),panel,centre,diameter);
  }
  const point=handles(p,panel).find(h=>h.id===id)?.pixel;
  return {parameters:p,pointer_error_px:point?distance(point,target):Infinity};
 }
 function visibleHandles(p,panel,hogTarget){return handles(p,panel).map(h=>h.id==='far'&&hogTarget?{...h,pixel:hogTarget}:h)}
 function draw(ctx,p,panel,opacity,nativePerCss=1,selected='move',hogTarget=null,hogPlacing=false){ctx.save();ctx.globalAlpha=opacity;ctx.strokeStyle='#00ffff';ctx.lineWidth=4;ctx.shadowColor='#12313b';ctx.shadowBlur=2;
  const markings=lines(p,panel),far=handles(p,panel).find(h=>h.id==='far')?.pixel;
  for(const [index,line] of markings.entries()){if(index===5&&hogTarget&&hogPlacing)continue;if(index===5&&hogTarget)ctx.setLineDash([7*nativePerCss,5*nativePerCss]);ctx.beginPath();let started=false;for(const point of line){if(!point){started=false;continue}const x=(point[0]-(panel==='right'?.5:0))*1920,y=point[1]*1080;if(Math.abs(x)>1e5||Math.abs(y)>1e5){started=false;continue}ctx[started?'lineTo':'moveTo'](x,y);started=true}ctx.stroke();ctx.setLineDash([])}
  if(hogTarget&&far){ctx.strokeStyle='#ffac45';ctx.beginPath();let started=false;for(const point of markings[5]){if(!point){started=false;continue}const x=point[0]*1920-(panel==='right'?960:0)+hogTarget[0]-far[0],y=point[1]*1080+hogTarget[1]-far[1];ctx[started?'lineTo':'moveTo'](x,y);started=true}ctx.stroke()}
  ctx.shadowBlur=0;ctx.globalAlpha=1;
  for(const handle of visibleHandles(p,panel,hogTarget)){
   const [x,y]=[handle.pixel[0]-(panel==='right'?960:0),handle.pixel[1]],radius=7*nativePerCss;
   ctx.fillStyle=handle.id==='move'?'#ffdc5c':handle.id==='far'&&hogTarget?'#ffac45':handle.id.startsWith('shape')||handle.id==='far'?'#ff8cda':'#ffffff';ctx.strokeStyle=handle.id===selected?'#f6bf23':'#153943';ctx.lineWidth=(handle.id===selected?3:2)*nativePerCss;ctx.beginPath();
   if(handle.id.startsWith('shape')||handle.id==='far'){ctx.moveTo(x,y-radius*1.4);ctx.lineTo(x+radius*1.4,y);ctx.lineTo(x,y+radius*1.4);ctx.lineTo(x-radius*1.4,y);ctx.closePath()}else ctx.arc(x,y,radius,0,Math.PI*2);
   ctx.fill();ctx.stroke();ctx.font=`600 ${12*nativePerCss}px system-ui`;ctx.lineWidth=3*nativePerCss;ctx.strokeStyle='#16323d';const label=handle.id==='far'&&hogTarget?'Hog placement':handle.label,labelX=Math.min(x+12*nativePerCss,960-ctx.measureText(label).width-6*nativePerCss),labelY=Math.max(16*nativePerCss,y-10*nativePerCss);ctx.strokeText(label,labelX,labelY);ctx.fillStyle='#ffffff';ctx.fillText(label,labelX,labelY);
  }ctx.restore();
 }
  return {defaults,camera,lines,draw,fromRecord,handles,visibleHandles,edit,
   directDefaults,directFromTemplate,directHandles,directEdit,drawDirect};
 function directDefaults(panel){
  if(panel==='right'){
   const cx=1440;
   return {left:[cx-150,540],right:[cx+150,540],play:[cx,576],behind:[cx,508],hog:[cx,690]};
  }
  const cx=480;
  return {left:[cx-170,560],right:[cx+170,560],play:[cx,495],behind:[cx,635],hog:[cx,360]};
 }
 function projectHogOnCentreLine(pt,behind,play){
  const dx=play[0]-behind[0],dy=play[1]-behind[1],len2=dx*dx+dy*dy;
  if(len2<1e-6)return [...pt];
  const t=Math.max(1.15,((pt[0]-behind[0])*dx+(pt[1]-behind[1])*dy)/len2);
  return [behind[0]+t*dx,behind[1]+t*dy];
 }
 function directEdit(handles,id,target,panel){
  const h=structuredClone(handles);
  if(id==='hog'){
   const proj=directHomography(handles,panel);
   h.hog=[...target];
   if(proj){
    const tee=proj([0,0]);
    if(tee){
     const vx=target[0]-tee[0],vy=target[1]-tee[1],vlen=Math.hypot(vx,vy);
     if(vlen>1e-3){
      const ux=vx/vlen,uy=vy/vlen;
      let bestPlay=null,bestPlayErr=Infinity,bestBack=null,bestBackErr=Infinity;
      for(let i=0;i<720;i++){
       const a=i*2*Math.PI/720,pt=proj([1.829*Math.cos(a),1.829*Math.sin(a)]);
       if(!pt)continue;
       const dx=pt[0]-tee[0],dy=pt[1]-tee[1],along=dx*ux+dy*uy,perp=Math.abs(dx*uy-dy*ux);
       if(along>0&&perp<bestPlayErr){bestPlayErr=perp;bestPlay=pt}
       else if(along<0&&perp<bestBackErr){bestBackErr=perp;bestBack=pt}
      }
      if(bestPlay&&bestBack){h.play=bestPlay;h.behind=bestBack}
     }
    }
   }
  }else{
   h[id]=[...target];
   if(id==='play'||id==='behind')h.hog=projectHogOnCentreLine(h.hog,h.behind,h.play);
  }
  return h;
 }
 function directFromTemplate(p,panel){
  const s=panel==='left'?-1:1,proj=camera(p,panel);
  const pts={left:[-1.829,0,0],right:[1.829,0,0],play:[0,s*1.829,0],behind:[0,-s*1.829,0],hog:[0,s*6.401,0]};
  const out={};
  for(const [k,w] of Object.entries(pts)){const v=proj(w);if(!v)return directDefaults(panel);out[k]=[v[0]*1920,v[1]*1080]}
  return out;
 }
 function solve8(A,b){
  const M=A.map((row,i)=>[...row,b[i]]),n=8;
  for(let col=0;col<n;col++){
   let piv=col;for(let r=col+1;r<n;r++)if(Math.abs(M[r][col])>Math.abs(M[piv][col]))piv=r;
   if(Math.abs(M[piv][col])<1e-12)return null;
   [M[col],M[piv]]=[M[piv],M[col]];
   const d=M[col][col];for(let j=col;j<=n;j++)M[col][j]/=d;
   for(let r=0;r<n;r++)if(r!==col){const f=M[r][col];for(let j=col;j<=n;j++)M[r][j]-=f*M[col][j]}
  }
  return M.map(row=>row[n]);
 }
 function directHomography(h,panel){
  const s=panel==='left'?-1:1;
  const pairs=[[-1.829,0,h.left],[1.829,0,h.right],[0,s*1.829,h.play],[0,-s*1.829,h.behind],[0,s*6.401,h.hog]];
  const rows=[];
  for(const [X,Y,[u,v]] of pairs){
   rows.push([X,Y,1,0,0,0,-u*X,-u*Y,u]);
   rows.push([0,0,0,X,Y,1,-v*X,-v*Y,v]);
  }
  const AtA=Array.from({length:8},()=>Array(8).fill(0)),Atb=Array(8).fill(0);
  for(const r of rows)for(let i=0;i<8;i++){Atb[i]+=r[i]*r[8];for(let j=0;j<8;j++)AtA[i][j]+=r[i]*r[j]}
  const sol=solve8(AtA,Atb);if(!sol)return null;
  const H=[[sol[0],sol[1],sol[2]],[sol[3],sol[4],sol[5]],[sol[6],sol[7],1]];
  return ([X,Y])=>{const w=H[2][0]*X+H[2][1]*Y+H[2][2];if(w<=1e-6)return null;return [(H[0][0]*X+H[0][1]*Y+H[0][2])/w,(H[1][0]*X+H[1][1]*Y+H[1][2])/w]};
 }
 function directHandles(h){
  return [['left','Left ring',h.left],['right','Right ring',h.right],['play','Play ring',h.play],['behind','Back ring',h.behind],['hog','Hog line',h.hog]].map(([id,label,pixel])=>({id,label,pixel}));
 }
 function drawDirect(ctx,h,panel,opacity,nativePerCss=1,selected='left'){
  ctx.save();ctx.globalAlpha=opacity;ctx.strokeStyle='#00ffff';ctx.lineWidth=4;ctx.shadowColor='#12313b';ctx.shadowBlur=2;
  const proj=directHomography(h,panel),s=panel==='left'?-1:1,ox=panel==='right'?960:0;
  if(proj){
   const segs=[];
   for(const r of [1.829,1.219,.610])segs.push(Array.from({length:181},(_,i)=>{const a=i*2*Math.PI/180;return proj([r*Math.cos(a),r*Math.sin(a)])}));
   for(const [a,b] of [[[-3,0],[3,0]],[[0,-s*2],[0,s*14]],[[-3,s*6.401],[3,s*6.401]]])segs.push(Array.from({length:101},(_,i)=>proj([a[0]+(b[0]-a[0])*i/100,a[1]+(b[1]-a[1])*i/100])));
   for(const line of segs){ctx.beginPath();let started=false;for(const pt of line){if(!pt){started=false;continue}const x=pt[0]-ox,y=pt[1];if(Math.abs(x)>1e5||Math.abs(y)>1e5){started=false;continue}ctx[started?'lineTo':'moveTo'](x,y);started=true}ctx.stroke()}
  }
  ctx.shadowBlur=0;ctx.globalAlpha=1;
  for(const item of directHandles(h)){
   const x=item.pixel[0]-ox,y=item.pixel[1],radius=6*nativePerCss;
   const col=item.id==='hog'?'#ffac45':item.id==='play'||item.id==='behind'?'#ff8cda':'#ffffff';
   ctx.fillStyle='rgba(20,40,48,0.18)';
   ctx.strokeStyle=item.id===selected?'#f6bf23':col;ctx.lineWidth=(item.id===selected?2.6:2)*nativePerCss;
   ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();ctx.stroke();
   ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,1.4*nativePerCss,0,Math.PI*2);ctx.fill();
   ctx.font=`600 ${11*nativePerCss}px system-ui`;ctx.lineWidth=3*nativePerCss;ctx.strokeStyle='#16323d';
   const lx=Math.min(x+10*nativePerCss,960-ctx.measureText(item.label).width-6*nativePerCss),ly=Math.max(15*nativePerCss,y-8*nativePerCss);
   ctx.strokeText(item.label,lx,ly);ctx.fillStyle='#ffffff';ctx.fillText(item.label,lx,ly);
  }
  ctx.restore();
 }
})();
