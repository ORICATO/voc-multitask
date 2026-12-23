const tones=['#2360EA','#D43977','#069472','#1579CA','#FB7F1B','#EB7528','#00A2A5','#00A681','#8557CD','#C7882D','#E04074','#3472DE','#AA663F','#E24835','#3D75D3','#00AC77','#9865AF','#DB7136','#854AD4','#D38708'];
const ink='#102D41',muted='#53697A',teal='#007666',red='#BD3540',plum='#713FAC';
function titleList(ids){return ids.map(i=>db.names[i]).join('、')||'无'}
function ratio(n){return (n*100).toFixed(2)+'%'}
function labels(state,w,h){
 const source=atob(state),a=new Uint8Array(w*h);let at=0;
 for(let j=0;j<source.length;j+=4){
  const n=source.charCodeAt(j)+(source.charCodeAt(j+1)<<8)+(source.charCodeAt(j+2)<<16)
  a.fill(source.charCodeAt(j+3),at,at+n);at+=n
 } if(at!==w*h)throw Error('wrong shape');return a
}
function draw(can,img,row,idx,level,tiles){
 const W=img.naturalWidth||img.width,H=img.naturalHeight||img.height;
 const g=can.getContext('2d');g.drawImage(img,0,0,W,H)
 if(idx===-2)return;
 const gt=idx===-1,m=gt?null:row.models[idx];
 if(level!=='box'&&level!=='photo'){
   const a=labels(gt?row.gtmask:m.mask,W,H),pixels=g.getImageData(0,0,W,H),p=pixels.data;
   const palette=tones.map(t=>[1,3,5].map(i=>parseInt(t.slice(i,i+2),16)))
   const gtmask=level==='wrong'?labels(row.gtmask,W,H):null;
   for(let j=0;j<a.length;j++){
    const c=a[j],off=4*j
    if(level==='wrong'&&!gt){
     if(gtmask[j]!==255&&gtmask[j]!==c){p[off]=252;p[off+1]=39;p[off+2]=73}
     else{for(let k=0;k<3;k++)p[off+k]=p[off+k]*.75+42}
    }else if(c&&c!==255){
     let alpha=level==='mask'?.69:.44;
     for(let k=0;k<3;k++)p[off+k]=Math.round((1-alpha)*p[off+k]+alpha*palette[c-1][k])
    }
   }g.putImageData(pixels,0,0)
 }
 if(level==='mask'||level==='wrong'||level==='photo')return
 const b=gt?row.gt:m.det;const used=[];
 for(let [x,y,a,z,k,s,h] of [...b].reverse()){
   const bad=!gt&&h<0, color=bad?'#F2253B':tones[k]
   g.setLineDash(bad?[8,4]:[]);g.lineWidth=4.8;g.strokeStyle='rgba(255,255,255,.82)';g.strokeRect(x+1.6,y+1.6,Math.max(1,a-x-3.2),Math.max(1,z-y-3.2));
   g.strokeStyle=color;g.lineWidth=2.7;g.strokeRect(x+1.6,y+1.6,Math.max(1,a-x-3.2),Math.max(1,z-y-3.2));g.setLineDash([])
   let text=db.names[k]+(gt?'':' '+s.toFixed(2))+(bad?' ×':'')
   let fs=b.length>6?14:16
   g.font='bold '+fs+'px "Microsoft YaHei",sans-serif';g.textAlign='left';g.textBaseline='middle'
   const w=Math.ceil(g.measureText(text).width)+12,t=fs+7
   let options=[[x,y-t],[x,y+1],[a-w,y-t],[a-w,y+1],[x,z-t],[a-w,z-t],[x,z],[a-w,z]]
   let pick,penalty=Infinity
   for(let [l,v] of options){
    l=Math.max(0,Math.min(W-w,l));v=Math.max(0,Math.min(H-t,v))
    const cost=used.reduce((sum,[L,T,R,B])=>sum+Math.max(0,Math.min(l+w,R)-Math.max(l,L))*Math.max(0,Math.min(v+t,B)-Math.max(v,T)),0)
    if(cost<penalty){pick=[l,v];penalty=cost}
   }
   const [l,v]=pick;used.push([l,v,l+w,v+t]);g.fillStyle=bad?'#BD202F':'#112736';g.fillRect(l,v,w,t);g.fillStyle=color;g.fillRect(l,v,4,t)
   g.fillStyle='white';g.fillText(text,l+7,v+t*.48);
 }
}
function graphic(can,create,img,r,ref,ex,level='all'){
 const g=can.getContext('2d'),W=img.naturalWidth||img.width,H=img.naturalHeight||img.height
 function rect(x,y,w,h,c){g.fillStyle=c;g.fillRect(x,y,w,h)}
 function txt(x,y,s,size=25,weight=400,color=ink,align='left',width=1850){
  g.textAlign=align;g.fillStyle=color;g.textBaseline='middle'
  do{g.font=weight+' '+size+'px "Microsoft YaHei",sans-serif';size--}while(g.measureText(s).width>width&&size>13)
  g.fillText(s,x,y)
 }
 let c=ex[2]==='改善'?teal:ex[2]==='退步'?red:plum;
 rect(0,0,1920,1080,'white');rect(56,44,8,66,c)
 txt(86,76,ex[3],45,700,ink,'left',1375)
 txt(1864,73,r.id,32,700,muted,'right')
 txt(57,151,ex[4],27,400,ink,'left',1802)
 rect(56,196,1808,2,'#D6E2E9')
 const modes=[-2,-1,ref,0],titles=['原始图像','课程标注',db.info[ref].name,'VOC_1214']
 const old=r.models[ref],now=r.models[0]
 for(let j=0;j<4;j++){
  const id=modes[j],x=56+457*j;
  txt(x,245,titles[j],31,700,j===3?teal:ink)
  const a=create(W,H);draw(a,img,r,id,level)
  const scale=Math.min(437/W,475/H);rect(x,284,437,475,'#EFF3F6')
  g.drawImage(a,x+(437-W*scale)/2,284+(475-H*scale)/2,W*scale,H*scale)
  if(j===0){
   txt(x,814,'对比项目',25,700,muted)
   txt(x,872,'整图分类',25,500,ink)
   txt(x,926,'检测命中 / 误报 / 漏检',25,500,ink)
   txt(x,980,'单图 mIoU',25,500,ink)
  }else if(j===1){
   txt(x,814,'真值',25,700,muted)
   txt(x,872,titleList(r.truth),25,600,ink,'left',430)
   txt(x,926,r.gt.length+' 个标注框',25)
   txt(x,980,'有效像素 '+now.valid.toLocaleString('en-US'),24)
  }else{
   const m=r.models[id];txt(x,814,j===2?'参照模型':'当前模型',25,700,j===2?muted:teal)
   txt(x,872,titleList(m.classes),25,600,m.err?red:ink,'left',430)
   txt(x,926,[m.tp,m.fp,m.fn].join('   /   '),25,600,ink)
   txt(x,980,ratio(m.miou),27,700,ink)
   if(j===3){
     const delta=100*(now.miou-old.miou)
     txt(x+170,980,(delta>=0?'+':'')+delta.toFixed(2)+' 个百分点',22,600,delta>=0?teal:red)
   }
  }
 }
 rect(56,840,1808,1,'#D5E0E6');rect(56,1016,1808,1,'#D5E0E6')
 const warn=r.ignored.length?'分类忽略困难项（'+titleList(r.ignored)+'）':'分类采用各自锁定规则'
 txt(56,1047,'验证集 315 张    /    '+warn+'    /    检测分数 ≥ 0.50，同类 IoU ≥ 0.50    /    红色虚线框为误报    /    分割忽略标记 255',21,400,muted,'left',1800)
}
