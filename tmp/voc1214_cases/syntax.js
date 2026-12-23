
const db={};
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

const el=id=>document.getElementById(id),ref=()=>+el('ref').value
const create=(w,h)=>{let c=document.createElement('canvas');c.width=w;c.height=h;return c}
let active=0,arr=[],ix=0,version=0,current=null;
const choices=['全部','精选','分类改善','分类退步','检测改善','检测退步','检测有取舍','分割改善','分割退步','共同漏检','共同分割困难']
const exFor=r=>db.examples.find(z=>z[0]===r.id&&z[1]===ref())
function test(r,i){
 const z=r.deltas[ref()-1],a=r.models[0],b=r.models[ref()]
 return [true,!!exFor(r),z[0]==='改善',z[0]==='退步',z[1]==='改善',z[1]==='退步',z[1]==='有取舍',z[2]==='改善',z[2]==='退步',a.miss.some(k=>b.miss.includes(k)),a.miou<.50&&b.miou<.50][i]
}
function build(){
 const q=el('search').value.trim(),c=+el('cat').value
 const all=db.rows.filter(r=>r.id.includes(q)&&(c<0||r.gt.some(b=>b[4]===c)))
 el('filters').innerHTML='';choices.forEach((s,i)=>{const a=document.createElement('button');a.textContent=s+' '+all.filter(r=>test(r,i)).length;a.className=i===active?'selected':'';a.onclick=()=>{active=i;build()};el('filters').append(a)})
 arr=all.filter(r=>test(r,active))
 let sort=el('order').value
 function rank(r){return {'focus':exFor(r)?db.examples.indexOf(exFor(r)):1000,'low':r.models[0].miou,'best':-r.deltas[ref()-1][3],'worst':r.deltas[ref()-1][3],original:0}[sort]}
 arr.sort((a,b)=>rank(a)-rank(b));el('list').innerHTML=''
 arr.forEach((r,i)=>el('list').add(new Option(r.id,i)))
 ix=0;show()
}
function getLabels(m){return titleList(m.classes)}
function table(head,body){return '<table><thead><tr>'+head.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function show(){
 const token=++version,r=arr[ix];current=null
 el('stage').hidden=!r;el('empty').hidden=!!r
 el('prev').disabled=ix===0;el('next').disabled=!r||ix>=arr.length-1;el('export').disabled=true
 el('cnt').textContent=(r?ix+1:0)+' / '+arr.length;el('list').value=ix;if(!r)return
 let j=ref(),x=r.models[0],y=r.models[j],d=r.deltas[j-1]
 let title='分类'+d[0]+'，检测'+d[1]+'，分割'+d[2]
 const txt='显示命中 '+y.tp+' 个变为 '+x.tp+' 个，误报 '+y.fp+' 个变为 '+x.fp+' 个。单图 mIoU 变化 '+(d[3]>=0?'+':'')+d[3].toFixed(2)+' 个百分点。'
 const ex=exFor(r)||[r.id,j,'逐图分析',title,txt]
 el('title').textContent=r.id+'　'+ex[3]
 el('summary').textContent=ex[4]
 let grid=el('grid');grid.innerHTML='';let img=new Image()
 img.onload=()=>{
   if(token!==version)return
   for(let id of [-2,-1,j,0]){
    const label=id===-2?'原始图像':id===-1?'课程标注':db.info[id].name
    const box=document.createElement('article')
    const h=document.createElement('h3');h.textContent=label
    const frame=document.createElement('div');frame.className='frame'
    let can=create(img.width,img.height);draw(can,img,r,id,el('level').value);frame.append(can)
    frame.onclick=()=>{el('zoomhead').textContent=r.id+'　'+label;const big=create(img.width,img.height);big.getContext('2d').drawImage(can,0,0);el('zoom').replaceChildren(big);el('modal').showModal()}
    const m=r.models[id],fact=document.createElement('div');fact.className='facts'
    fact.innerHTML=id===-2?img.width+' × '+img.height+' 像素<br>分类'+d[0]+'，检测'+d[1]+'<br>分割变化 '+(d[3]>0?'+':'')+d[3].toFixed(2)+' 个百分点':id===-1?'分类 '+titleList(r.truth)+'<br>标注框 '+r.gt.length+' 个<br>分类忽略项 '+titleList(r.ignored):
        '分类 <span class="'+(m.err?'warn':'')+'">'+getLabels(m)+'</span><br>命中 '+m.tp+'　误报 '+m.fp+'　漏检 '+m.fn+'<br>单图 mIoU <b>'+ratio(m.miou)+'</b><br>错分像素 '+m.pixelerr.toLocaleString()
    box.append(h,frame,fact);grid.append(box)
   }
   current={img,r,j,ex};el('export').disabled=false
 }
 img.src='data:image/jpeg;base64,'+r.img
 let cats=Array.from(new Set([...Object.keys(x.iou),...Object.keys(y.iou)])).map(Number).filter(k=>k>0).sort((a,b)=>a-b)
 const pct=(m,k)=>m.iou[k]==null?'无并集':ratio(m.iou[k])
 el('legend').innerHTML='前景图例　'+cats.map(c=>'<span><i class="dot" style="background:'+tones[c-1]+'"></i>'+db.names[c-1]+'</span>').join('')
 const line=(m,k)=>m.best[k].conf===null?'无匹配':m.best[k].conf.toFixed(3)
 el('detail').innerHTML='<details><summary>各类分割 IoU 和分类错误</summary>'+table(['前景类别',db.info[j].name,'VOC_1214'],cats.map(c=>[db.names[c-1],pct(y,c),pct(x,c)]))+table(['分类错误',db.info[j].name,'VOC_1214'],[['误报',titleList(y.cfp),titleList(x.cfp)],['漏报',titleList(y.cfn),titleList(x.cfn)]])+'</details><details><summary>逐目标匹配详情，含低分框</summary><p>按全部导出框从高到低一对一匹配。下表给出匹配框分数，低于 0.50 的匹配框不显示在图片中。</p>'+table(['标注目标',db.info[j].name+' 分数','VOC_1214 分数','原图左上角（从 1 起）'],r.gt.map((v,k)=>[(k+1)+' '+db.names[v[4]],line(y,k),line(x,k),(v[0]+1)+', '+(v[1]+1)]))+'</details>'
}
el('modeltable').innerHTML=table(['模型','Macro-F1','mAP50','mAP75','mIoU','均值'],db.info.map(v=>[v.name,...['F1','AP50','AP75','mIoU','mean'].map(k=>ratio(v[k]))]))
el('prev').onclick=()=>{if(ix>0){ix--;show()}};el('next').onclick=()=>{if(ix+1<arr.length){ix++;show()}}
el('close').onclick=()=>el('modal').close();el('list').onchange=()=>{ix=+el('list').value;show()};el('level').onchange=show
el('ref').onchange=()=>{const was=arr[ix]?.id;active=0;build();const at=arr.findIndex(e=>e.id===was);if(at>=0){ix=at;show()}}
el('cat').onchange=build;el('order').onchange=build;el('search').oninput=()=>{active=0;build()}
el('reset').onclick=()=>{el('search').value='';el('cat').value=-1;el('ref').value=1;el('order').value='focus';el('level').value='all';active=0;build()}
el('export').onclick=()=>{if(!current)return;let {img,r,j,ex}=current;const can=create(1920,1080);graphic(can,create,img,r,j,ex);let a=document.createElement('a');a.download=r.id+'_'+db.info[j].name+'_vs_VOC_1214.png';a.href=can.toDataURL();a.click()}
db.names.forEach((c,i)=>el('cat').add(new Option(c,i)))
build()
