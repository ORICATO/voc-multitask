(()=>{
'use strict';
const q=(sel,r=document)=>r.querySelector(sel);
const qa=(sel,r=document)=>[...r.querySelectorAll(sel)];
const db=JSON.parse(q('#data').textContent);
const sign=(n,d=4)=>(n===0?'':n<0?'−':'+')+Math.abs(n).toFixed(d);
function section(){
 const links=qa('nav a');
 const position=110+Math.min(innerHeight*.18,170);
 const top=links.filter(a=>q(a.hash).getBoundingClientRect().top<=position).pop();
 links.forEach(a=>{
  a.classList.toggle('active',a===top);
  if(a===top)a.setAttribute('aria-current','location');
  else a.removeAttribute('aria-current');
 });
}
let ticking=false;
function syncNav(){
 if(ticking)return;
 ticking=true;
 requestAnimationFrame(()=>{section();ticking=false;});
}
window.addEventListener('scroll',syncNav,{passive:true});
window.addEventListener('resize',syncNav);
syncNav();
q('#print').addEventListener('click',()=>window.print());
qa('button[data-layer]').forEach(button=>button.addEventListener('click',()=>{
 const active=button.getAttribute('aria-pressed')==='true';
 button.setAttribute('aria-pressed',String(!active));
 button.closest('.layers').classList.toggle('hide-'+button.dataset.layer,active);
}));
const viewer=q('#viewer'),stage=q('#stage');
let current=0,pics=[];
function drawPhoto(i){
 current=(i+pics.length)%pics.length;
 const pic=pics[current];
 const layers=pic.closest('.layers');
 const node=document.createElement('div');
 node.className='enlarge '+pic.classList[1];
 node.style.aspectRatio=pic.style.aspectRatio;
 node.style.width='min(100%, '+(71*parseFloat(q('img',pic).getAttribute('width'))/parseFloat(q('img',pic).getAttribute('height')))+'dvh)';
 node.innerHTML=pic.innerHTML;
 ['hide-boxes','hide-mask'].forEach(c=>node.classList.toggle(c,layers.classList.contains(c)));
 stage.replaceChildren(node);
 q('#viewer-title').textContent=pic.dataset.caption;
 q('#image-count').textContent=String(current+1)+' / '+pics.length;
 q('.dialogfoot',viewer).hidden=pics.length===1;
}
qa('.pic').forEach(pic=>pic.addEventListener('click',()=>{
 pics=qa('.pic',pic.closest('.trio')||pic.closest('figure'));
 drawPhoto(pics.indexOf(pic));
 viewer.showModal();
}));
q('#prev').onclick=()=>drawPhoto(current-1);
q('#next').onclick=()=>drawPhoto(current+1);
q('#close').onclick=()=>viewer.close();
viewer.addEventListener('click',e=>{if(e.target===viewer)viewer.close()});
viewer.addEventListener('keydown',e=>{
 if(e.key==='ArrowRight')drawPhoto(current+1);
 if(e.key==='ArrowLeft')drawPhoto(current-1);
});
viewer.addEventListener('close',()=>stage.replaceChildren());
function selected(selector){return q(selector+' [aria-pressed=true]').dataset.val}
function plot(){
 const m=selected('#modelButtons'),pair=selected('#compareButtons'),a=pair[0],b=pair[1];
 const data=db.scores[m],ci=db.cis[m][pair];
 const rows=db.keys.map((k,i)=>({name:db.names[i],delta:data[a][i]-data[b][i],lo:100*ci[k][0],hi:100*ci[k][1]}));
 const start=Math.min(-1,Math.floor(Math.min(...rows.map(x=>x.lo))));
 const end=Math.max(1,Math.ceil(Math.max(...rows.map(x=>x.hi))));
 const loc=x=>((x-start)/(end-start)*100).toFixed(5)+'%';
 const title=(m==='native'?'基础三头':'完整模型')+' · '+a+' − '+b;
 q('#chart').setAttribute('aria-label',title+'，差值和 95% 配对区间，单位为百分点');
 const tick=[start,0,end].map(n=>'<span style="left:'+loc(n)+'">'+sign(n,0)+'</span>').join('');
 const header='<div class="row head"><span>指标</span><div class="ticks" aria-hidden="true">'+tick+'</div><span>差值</span><span>95% 配对区间</span></div>';
 q('#chart').innerHTML=header+rows.map(({name,delta,lo,hi},j)=>
  '<div class="row '+(delta<0?'negative':'positive')+(j===4?' sum':'')+'"><span class="metric">'+name+'</span>'+
  '<div class="plot" aria-hidden="true"><i class="zero" style="left:'+loc(0)+'"></i><i class="whisker" style="left:'+loc(lo)+';width:'+((hi-lo)/(end-start)*100)+'%"></i><i class="point" style="left:'+loc(delta)+'"></i></div>'+
  '<span class="est">'+sign(delta)+'</span><span class="range">['+sign(lo)+', '+sign(hi)+']</span></div>').join('');
 const r=rows[4],signed=rows.slice(0,4).filter(x=>x.lo>0||x.hi<0);
 const sentence=signed.length?signed.map(x=>x.name+' '+(x.delta>0?'提高':'下降')+' '+Math.abs(x.delta).toFixed(2)+' 个百分点，区间'+(x.lo>0?'高于':'低于')+'零').join('。')+'。':'四个单项的区间也均包含零。';
 q('#interpret').textContent=title+'　'+a+' 组均值比 '+b+' 组'+(r.delta>0?'高':'低')+' '+Math.abs(r.delta).toFixed(2)+' 个百分点，区间包含零。'+sentence;
}
qa('#compareButtons button,#modelButtons button').forEach(el=>el.addEventListener('click',()=>{
 qa('button',el.parentElement).forEach(btn=>btn.setAttribute('aria-pressed',String(btn===el)));
 plot();
}));
plot();document.body.classList.add('interactive');
})();
