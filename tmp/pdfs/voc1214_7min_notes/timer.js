(()=>{
'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const pages=$$('article'),buttons=$$('nav button'),result=$('.result'),modal=$('dialog');
const pad=n=>String(n).padStart(2,'0');
const fmt=s=>pad(Math.floor(Math.max(0,s)/60))+':'+pad(Math.floor(Math.max(0,s)%60));
let current=0,elapsed=0,since=null,finished=false,slot=-1;
const now=()=>Math.max(0,elapsed+(since===null?0:Date.now()-since));
function render(){
 const s=Math.floor(now()/1000),page=pages[current],end=Number(page.dataset.end),left=end-s;
 $('#elapsed').textContent=fmt(s);
 $('.track div').style.width=Math.min(100,s*100/420)+'%';
 document.body.classList.toggle('late',s>=390||s>=end);
 document.body.classList.toggle('over',s>420);
 $('#play').textContent=finished?'再练一次':since!==null?'暂停计时':elapsed>0?'继续计时':'开始计时';
 let msg='正文 6 分 30 秒，预留 30 秒。手动翻页，计时不中断。';
 if(since!==null||elapsed>0){
  msg=s>=420?'已到 7 分钟，请结束。':s>=390?'进入机动时间，剩余 '+fmt(420-s)+'，请尽快结束。':s>=370?'请直接进入第 5 页收尾句。':left<=0?'已到建议翻页时间，可以跳过标有“可略”的句子。':'全程剩余 '+fmt(420-s)+'　·　'+(s<Number(page.dataset.start)?'当前页提前，放慢语速。':(current===4?'到收尾还有 '+fmt(370-s):'距建议翻页还有 '+fmt(left)));
  if(since===null&&!finished)msg='暂停中　'+msg;
 }
 if(finished)msg='本轮排练已结束。';
 const pace=page.querySelector('.pace-msg');
 pace.textContent=finished?'本轮已完成':(!s&&since===null)?'':left>0?'距节点 '+fmt(left):'已过节点 '+fmt(-left);
 $('#status').textContent=msg;
 pages[4].querySelector('.next').textContent=finished||(!elapsed&&since===null)?'回到首页':'结束排练';
}
function toggle(){
 if(finished)reset();
 if(since===null)since=Date.now();
 else{elapsed=now();since=null}
 render();
}
function finish(){
 if(finished){reset();return}
 if(since===null&&elapsed===0){reveal(0);return}
 elapsed=now();since=null;finished=true;
 const t=Math.ceil(elapsed/1000);
 elapsed=t*1000;
 result.hidden=false;
 result.textContent='本轮用时 '+fmt(t)+'。'+(t>420?'超时 '+fmt(t-420)+'，下次可以切换精简稿。':t>390?'还剩 '+fmt(420-t)+'。建议下次少讲一个例子，留出翻页时间。':'还剩 '+fmt(420-t)+'，有足够的停顿时间。');
 render();reveal(4);
}
function reset(){
 since=null;elapsed=0;finished=false;result.hidden=true;reveal(0)
}
function reveal(index){
 if(index<0||index>=pages.length)return;
 current=index;slot=-1;
 pages.forEach((page,i)=>{
   page.hidden=i!==index;
   page.querySelector('.focus').hidden=true;
   page.querySelectorAll('.cue').forEach(el=>el.setAttribute('aria-pressed','false'));
   if(i===index)buttons[i].setAttribute('aria-current','page');else buttons[i].removeAttribute('aria-current');
 });
 window.scrollTo(0,0);render();
}
function point(i){
 const p=pages[current],focus=p.querySelector('.focus'),cues=[...p.querySelectorAll('.cue')];
 slot=(i<0||i>=cues.length||slot===i)?-1:i;
 cues.forEach((e,n)=>e.setAttribute('aria-pressed',String(n===slot)));
 const coords=cues[slot]?.dataset.rect;focus.hidden=!coords;
 if(coords){
   const [x,y,w,h]=coords.split(',').map(Number);
   Object.assign(focus.style,{left:x/15+'%',top:y/8.44+'%',width:w/15+'%',height:h/8.44+'%'});
 }
}
const large=$('.window img'),frame=$('.window');let zoom=1;
function scale(to){
 const w=frame.clientWidth;
 const relx=(frame.scrollLeft+w/2)/Math.max(1,large.offsetWidth),rely=(frame.scrollTop+frame.clientHeight/2)/Math.max(1,large.offsetHeight);
 zoom=Math.max(1,Math.min(7,to));
 large.style.width=Math.floor(Math.min(w,(innerHeight*.96-56)*16/9)*zoom)+'px';
 frame.scrollLeft=zoom===1?0:relx*large.offsetWidth-w/2;
 frame.scrollTop=zoom===1?0:rely*large.offsetHeight-frame.clientHeight/2;
 $('#smaller').disabled=zoom<=1;$('#larger').disabled=zoom>=7
}
function enlarge(){
 $('.dialogbar b').textContent='第 '+(current+1)+' 页　'+buttons[current].querySelector('span').firstChild.textContent;
 large.src=pages[current].querySelector('.slide img').src;
 modal.showModal();scale(1);$('#exit').focus()
}
$('#smaller').onclick=()=>scale(zoom/1.5);$('#larger').onclick=()=>scale(zoom*1.5);$('#fit').onclick=()=>scale(1);$('#exit').onclick=()=>modal.close();
modal.onclick=e=>{if(e.target===modal)modal.close()};
window.addEventListener('resize',()=>{if(modal.open)scale(zoom)});
pages.forEach((p,i)=>{
 const t=buttons[i].querySelector('time');t.dataset.short=t.textContent.slice(0,5);
 buttons[i].onclick=()=>reveal(i);
 p.querySelector('.prev').onclick=()=>reveal(i-1);
 p.querySelector('.next').onclick=()=>i===4?finish():reveal(i+1);
 p.querySelector('.expand').onclick=p.querySelector('.slide').onclick=enlarge;
 p.querySelectorAll('.cue').forEach((b,j)=>{b.onclick=()=>point(j)});
});
$('#short').onclick=()=>$('#short').setAttribute('aria-pressed',String(document.body.classList.toggle('brief')));
$('#play').onclick=toggle;$('#reset').onclick=reset;
$('#printBtn').onclick=()=>{if(since!==null)toggle();window.print()};
document.addEventListener('keydown',e=>{
 if(modal.open||e.altKey||e.shiftKey||e.ctrlKey||e.metaKey)return;
 if(e.code==='Space'&&e.target.tagName!=='SUMMARY'){e.preventDefault();if(!e.repeat)toggle()}
 else if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();reveal(current+(e.key==='ArrowRight'?1:-1))}
 else if(e.key==='ArrowUp'||e.key==='ArrowDown'){
   e.preventDefault();const items=pages[current].querySelectorAll('.cue');
   const to=e.key==='ArrowUp'?Math.max(0,slot-1):Math.min(items.length-1,slot+1);
   if(to!==slot)point(to);
   if(innerWidth>920)items[to].scrollIntoView({block:'nearest'});
 }
 else if(e.key==='Escape')point(-1);
});
reveal(0);setInterval(()=>{if(since!==null)render()},200)
})();
