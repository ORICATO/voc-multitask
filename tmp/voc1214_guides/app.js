(function(){
'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const isModel=document.body.classList.contains('model');
const nav=$$('nav a');
function track(){
 const y=$('.mast').getBoundingClientRect().bottom+70;
 let selected=nav.filter(a=>$(a.hash).getBoundingClientRect().top<=y).pop();
 if(window.scrollY+innerHeight>=document.documentElement.scrollHeight-3)selected=nav.at(-1);
 nav.forEach(a=>a===selected?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'));
}
track();
window.addEventListener('scroll',track,{passive:true});
window.addEventListener('resize',track);
function toggle(group,key){
 const target=$('[data-switch="'+group+'"]');
 target.querySelectorAll('button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.key===String(key))));
 if(group==='view'){
   $('.scene canvas').hidden=!['mask','both'].includes(key);
   $('.scene svg').toggleAttribute('hidden',!['box','both'].includes(key));
 }else if(group==='atlas'){
   $$('#atlas img').forEach(im=>im.hidden=im.dataset.pane!==String(key));
 }else if(group==='metric')metricChart(Number(key));
 else if(group==='log')logChart(key);
}
$$('.switch button').forEach(btn=>btn.addEventListener('click',()=>toggle(btn.parentNode.dataset.switch,btn.dataset.key)));

const viewer=$('#viewer'), frame=$('.vbody'), view=frame.querySelector('img');
let zoom=1;
function scale(factor,reset=false){
 const next=Math.max(1,Math.min(factor,6)), w=frame.clientWidth;
 const vx=(frame.scrollLeft+w/2)/Math.max(view.offsetWidth,1);
 const vy=(frame.scrollTop+frame.clientHeight/2)/Math.max(view.offsetHeight,1);
 const base=Math.min(w,(window.innerHeight*.96-65)*view.naturalWidth/view.naturalHeight);
 view.style.width=Math.floor(base*next)+'px';
 zoom=next;
 frame.scrollLeft=reset?0:vx*view.offsetWidth-w/2;
 frame.scrollTop=reset?0:vy*view.offsetHeight-frame.clientHeight/2;
 $('#minus').disabled=next<=1;$('#plus').disabled=next>=6;
}
function showImage(src){
 $('#modal-heading').textContent=src.alt;
 view.alt=src.alt;
 view.onload=()=>scale(1,true);
 view.src=src.src;
 viewer.showModal();
 if(view.complete&&view.naturalWidth)scale(1,true);
 $('#close').focus();
}
$$('[data-zoom]').forEach(b=>b.onclick=()=>showImage(b.dataset.zoom==='atlas'?$('#atlas img:not([hidden])'):$('#'+b.dataset.zoom)));
$$('.diagram, .case img').forEach(el=>el.onclick=()=>showImage(el));
$('#close').onclick=()=>viewer.close();
$('#plus').onclick=()=>scale(zoom*1.5);
$('#minus').onclick=()=>scale(zoom/1.5);
$('#fit').onclick=()=>scale(1,true);
viewer.onclick=e=>{if(e.target===viewer)viewer.close()};
window.addEventListener('resize',()=>{if(viewer.open&&view.naturalWidth)scale(zoom)});
if(isModel){
 const canvas=$('.scene canvas'),ctx=canvas.getContext('2d'),mask=new Image();
 mask.onload=function(){
  ctx.drawImage(mask,0,0);
  const a=ctx.getImageData(0,0,500,375),rgba=a.data;
  for(let i=0;i<rgba.length;i+=4){
   const code=rgba[i];
   if(code===12)rgba.set([255,191,70,255],i);
   else if(code===15)rgba.set([61,255,199,255],i);
   else rgba[i+3]=0;
  }
  ctx.putImageData(a,0,0);
 };
 mask.src=canvas.dataset.source;
 const probability=$('#p4'),step=$('#stride');
 function extent(){
   const p=+probability.value, exp=3+p/100, s=+step.value;
   $('#p4out').textContent=p+'%';
   [100-p,p].forEach((value,i)=>{
     const bar=$('.bin[data-id="'+(i+3)+'"] span');
     bar.style.height=value+'%';bar.querySelector('b').textContent=value+'%';
   });
   $('#expect').textContent='3 × '+(1-p/100).toFixed(2)+' + 4 × '+(p/100).toFixed(2)+' = '+exp.toFixed(2)+' 格';
   $('#extent').textContent=exp.toFixed(2)+' × '+s+' = '+(s*exp).toFixed(2)+' 像素';
 }
 function reset(){probability.value='30';step.value='8';extent()}
 probability.oninput=extent;step.onchange=extent;$('.reset').onclick=reset;extent();
}

const records=isModel?null:JSON.parse($('#training-data').textContent);
const names=['分类 Macro-F1','检测 mAP50','检测 mAP75','分割 mIoU','三项均值'];
function chart(id,series,options){
 const region=$('#'+id), {dark,unit,step,selected,domain,caption,update}=options;
 const w=470,h=dark?208:177,l=43,t=17,r=w-18,b=h-30,n=series.length;
 const index=selected/step-1,[low,high,tick]=domain;
 const x=i=>l+(r-l)*i/(n-1),y=d=>b-(b-t)*(d-low)/(high-low);
 const ink=dark?'#c2dfe2':'#4a6674', stroke=dark?'#62e3cd':'#00796c', dot=dark?'#ffbf6a':'#cd6519';
 const grid=dark?'#32505a':'#d7e4e6',paper=dark?'#0c2b36':'#fff';
 function line(x1,y1,x2,y2,c,a=''){return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" '+a+'/>'}
 function txt(px,py,value,anchor,shade=ink){return '<text x="'+px+'" y="'+py+'" text-anchor="'+anchor+'" font-size="13" fill="'+shade+'">'+value+'</text>'}
 let html='<svg class="plot" viewBox="0 0 '+w+' '+h+'" tabindex="0" role="slider" aria-label="'+caption+'，左右方向键查看轮次" aria-valuemin="'+step+'" aria-valuemax="'+n*step+'" aria-valuenow="'+selected+'">';
 html+='<defs><linearGradient id="grad-'+id+'" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="'+stroke+'" stop-opacity=".24"/><stop offset="100%" stop-color="'+stroke+'" stop-opacity=".012"/></linearGradient></defs>';
 for(let v=low;v<=high+.00001;v+=tick){
   html+=line(l,y(v),r,y(v),grid)+txt(l-10,y(v)+4,Number(v.toFixed(2))+unit,'end');
 }
 const path=series.map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ');
 html+='<path d="'+path+' L'+r+' '+b+' H'+l+' Z" fill="url(#grad-'+id+')"/>';
 html+='<path d="'+path+'" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.8" stroke="'+stroke+'" fill="none"/>';
 html+=line(x(index),t,x(index),b,dot,'stroke-dasharray="4 4" stroke-width="1.6"');
 series.forEach((v,i)=>{
   const ep=(i+1)*step, active=i===index;
   if(dark||ep%5===0||ep===1){
    html+=txt(x(i),b+21,ep+(ep===n*step?' 轮':''),'middle',active?dot:ink);
    html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(active?5.5:dark?4:2.5)+'" stroke-width="2" fill="'+(active?dot:paper)+'" stroke="'+(active?dot:stroke)+'"/>';
   }
 });
 html+='<circle class="hover-dot" fill="none" stroke="'+(dark?'#fff':'#203d49')+'" stroke-width="1.4" r="9" opacity="0"/>';
 html+='<rect class="hover-target" x="'+(l-12)+'" y="0" width="'+(r-l+24)+'" height="'+h+'" fill="transparent"/></svg>';
 region.innerHTML=html;
 const svg=region.firstElementChild, circle=svg.querySelector('.hover-dot');
 let active=index;
 function display(i){
    active=Math.max(0,Math.min(n-1,i));
    const epoch=(active+1)*step;
    circle.setAttribute('cx',x(active));circle.setAttribute('cy',y(series[active]));
    circle.setAttribute('opacity',active===index?'0':'1');
    svg.setAttribute('aria-valuenow',epoch);
    svg.setAttribute('aria-valuetext','第 '+epoch+' 轮，'+series[active].toFixed(3)+unit);
    update(epoch,series[active]);
 }
 function point(e){
   const rect=svg.getBoundingClientRect();
   display(Math.round(((e.clientX-rect.x)*w/rect.width-l)*(n-1)/(r-l)));
 }
 svg.onpointermove=e=>{if(e.pointerType==='mouse')point(e)};
 svg.onpointerdown=point;
 svg.onpointerleave=e=>{if(e.pointerType==='mouse')display(index)};
 svg.onblur=()=>display(index);
 svg.onkeydown=e=>{
  const choices={ArrowRight:active+1,ArrowUp:active+1,ArrowLeft:active-1,ArrowDown:active-1,Home:0,End:n-1,Escape:index};
  if(e.key in choices){e.preventDefault();display(choices[e.key])}
 };
 display(index);
}
function metricChart(key){
 const ranges=[[92,96,1],[65,90,5],[30,70,10],[83,87,1],[80,90,2]];
 chart('metric-plot',records.metrics.map(row=>row[key]),{dark:true,unit:'%',step:5,selected:30,domain:ranges[key],caption:names[key],update:(e,v)=>{
  $('#m-ep').textContent='第 '+e+' 轮';$('#m-val').textContent=v.toFixed(2)+'%';
 }});
}
function logChart(key){
 const isLR=key==='lr';
 $('#log-note').textContent=isLR?'纵轴为每轮最后一个批次的学习率乘以 10,000。联合训练图显示基础任务头的学习率，分支训练图显示两个补充分支的学习率。':'两阶段的损失定义不同，数值不能直接比较。分支总损失按训练代码的七项权重从日志还原。橙色标出用于合并的轮次。';
 records[key].forEach((values,j)=>{
  const which='s'+(j+1);
  chart(which+'-plot',values.map(x=>isLR?x*10000:x),{dark:false,unit:'',step:1,selected:30,domain:isLR?[0,8,2]:[0,10,2],caption:['联合训练','分支训练'][j]+(isLR?'学习率乘一万':'损失'),update:(ep,v)=>{
   $('#'+which+'-val').textContent='第 '+ep+' 轮 · '+(isLR?(v/10000).toFixed(7):v.toFixed(3));
  }});
 });
}
if(!isModel){metricChart(4);logChart('loss')}
let saved;
window.addEventListener('beforeprint',()=>{
 if(viewer.open)viewer.close();
 saved={toggles:$$('.switch button[aria-pressed=true]').map(b=>[b.parentNode.dataset.switch,b.dataset.key]),p:$('#p4')?.value,s:$('#stride')?.value};
 if(isModel){toggle('view','both');toggle('atlas',1);$('.reset').click()}
 else {toggle('metric',4);toggle('log','loss')}
});
window.addEventListener('afterprint',()=>{
 if(!saved)return;
 saved.toggles.forEach(t=>toggle(...t));
 if(isModel){$('#p4').value=saved.p;$('#stride').value=saved.s;$('#p4').dispatchEvent(new Event('input'))}
 saved=null;
});
$('.print').onclick=()=>window.print();
})();
