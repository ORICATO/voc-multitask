import fs from 'node:fs'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
import {spawn} from 'node:child_process'
import {setTimeout as delay} from 'node:timers/promises'
import assert from 'node:assert/strict'
const folder=path.resolve('tmp/model_log_20261213'),file=path.resolve('outputs/模型优化.html')
const profile=path.join(folder,'cdp-'+Date.now())
const browser=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',['--headless=new','--disable-gpu','--disable-extensions','--no-default-browser-check','--no-first-run','--disable-background-networking','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{windowsHide:true,stdio:'ignore'})
let socket
try{
 let pfile=path.join(profile,'DevToolsActivePort')
 for(let i=0;i<100&&!fs.existsSync(pfile);i++)await delay(120)
 let port=Number(fs.readFileSync(pfile,'utf8').split('\n')[0])
 let targets=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()
 let sock=targets.find(t=>t.type==='page')
 socket=new WebSocket(sock.webSocketDebuggerUrl)
 let calls=new Map(),seq=0,problems=[],net=[]
 socket.onmessage=({data})=>{
  const m=JSON.parse(data)
  if(m.id && calls.has(m.id)) {const cb=calls.get(m.id);calls.delete(m.id);if(m.error)cb[1](Error(m.error.message));else cb[0](m.result)}
  if(m.method==='Runtime.exceptionThrown'){problems.push(m.params.exceptionDetails.exception?.description??m.params.exceptionDetails.text);console.log(problems.at(-1))}
  if(m.method==='Network.requestWillBeSent'&&/https?:/.test(m.params.request.url.slice(0,7)))net.push(m.params.request.url)
 }
 await new Promise((ok,bad)=>{socket.onopen=ok;socket.onerror=bad})
 function cdp(method,params={}){
   return new Promise((ok,bad)=>{let id=++seq;calls.set(id,[ok,bad]);socket.send(JSON.stringify({id,method,params}))})
 }
 async function ev(expression){
    const res=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})
    if(res.exceptionDetails)throw Error(res.exceptionDetails.exception?.description??res.exceptionDetails.text)
    return res.result.value
 }
 const screen=(width,height)=>cdp('Emulation.setDeviceMetricsOverride',{width,height,mobile:false,deviceScaleFactor:1})
 async function snap(k){await delay(160);let r=await cdp('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(folder,k+'.png'),Buffer.from(r.data,'base64'))}
 async function scroll(section){await ev('document.getElementById("'+section+'").scrollIntoView({behavior:"instant",block:"start"})');await delay(100)}
 for(let key of ['Page','Runtime','Network'])await cdp(key+'.enable')
 await screen(1310,960)
 await cdp('Page.navigate',{url:pathToFileURL(file).href})
 for(let i=0;i<100;i++){if(await ev('document.body?.dataset.caseDone'))break;await delay(100)}
 assert.ok(await ev('document.body.dataset.caseDone'))
 assert.equal(await ev('D.cases.length'),56)
 console.log(await ev('({rows:all("#historyRows tr").length,chapters:phases.length,versions:all("#metrics tr").length,models:all("#archive tr").length,classes:all("#cats tr").length,graphs:all(".trace svg").length,ablation:all("#ablation tr").length})'))
 await snap('cover')
 await scroll('evolution'); await snap('timeline')
 await ev('all("#filters button")[1].click(); $("expand").click()')
 assert.equal(await ev('phases.filter(n=>!n.hidden&&n.open).length'),4)
 await ev('all("#filters button")[0].click();phases.forEach((v,i)=>v.open=i===7)')
 await scroll('structure');await snap('arch')
 await scroll('inventory');await snap('inventory')
 for(const [role,count] of [['new',5],['train',3],['old',8],['all',16]]){
    const n=await ev('document.querySelector("[data-role='+role+']").click();all(".inventory tbody tr").filter(r=>!r.hidden).length')
    assert.equal(n,count)
 }
 await scroll('evidence');await ev('all("#subsets button")[2].click()');assert.ok(await ev('$("metrics").textContent.includes("89.327")'));await snap('evidence')
 await ev('all("#subsets button")[0].click();all("#sort [data-key]")[2].click();$("asc").click()')
 assert.equal(await ev('$("cats").firstElementChild.firstElementChild.textContent'),'船')
 await scroll('gallery')
 let photos=await ev('(async()=>{let tests=0;for(const tab of all("#caseFilters button")){tab.click();for(let x=0;x<itemsCount();x++){if(x)$("next").click();for(let i=0;i<100&&+document.body.dataset.caseDone!==serial;i++)await new Promise(r=>setTimeout(r,12));if(+document.body.dataset.caseDone!==serial)throw Error("failed on "+serial);if(!$("canvasR").width||!$("canvasL").height)throw Error("zero canvas");tests++}}function itemsCount(){return selected.length}return tests})()')
 assert.equal(photos,56)
 console.log('Verified',photos,'cases')
 const csv=await ev('(async()=>{const make=URL.createObjectURL,click=HTMLAnchorElement.prototype.click;let obj=null;try {URL.createObjectURL=blob=>{obj=blob;return "blob:local"};HTMLAnchorElement.prototype.click=()=>{};$("download").click();return (await obj.text()).split(String.fromCharCode(10)).map(x=>x.trim())}finally{URL.createObjectURL=make;HTMLAnchorElement.prototype.click=click}})()')
 assert.equal(csv.length,31)
 assert.ok(csv.some(x=>x.includes("88.988601")))
 assert.ok(await ev('document.getElementById("archive").textContent.includes("80.504") && !/(undefined|NaN|@@PAYLOAD@@|null)/.test(document.body.innerText)'))
 console.log("CSV rows",csv.length-1)
 for(const [i,name] of [[0,'boxes'],[4,'seg'],[6,'tiny'],[8,'class']]){
    await ev('all("#caseFilters button")['+i+'].click()')
    if(!i){await ev('$("loc").click()');await delay(100);assert.equal(await ev('$("modelR").textContent'),'Loc')}
    await scroll('gallery');await snap(name)
 }
 await ev('all("#caseFilters button")[0].click()');await scroll('records');await snap('training')
 for(const w of [320,375,430,700,780,810,900,1024,1100,1280,1480]){
   await screen(w,890); await delay(50)
   let sizes=await ev('({sw:document.documentElement.scrollWidth,cw:document.documentElement.clientWidth,wide:all(".book summary,.view,.cards,.panel,.module,.summary,.tag,.hero,.chart,.stat").filter(n=>n.scrollWidth>n.clientWidth+3).map(n=>n.className)})')
   console.log(w,sizes)
   if(w===375){await ev('window.scrollTo({top:0,behavior:"instant"})');await snap("phone");await scroll('evolution');await snap("phone2");await scroll('gallery');await snap('phone3')}
 }
 await screen(1400,950);await ev('window.scrollTo({top:0,behavior:"instant"})')
 await cdp('Emulation.setEmulatedMedia',{media:'print'})
 let pdf=await cdp('Page.printToPDF',{printBackground:true,preferCSSPageSize:true,displayHeaderFooter:false})
 fs.writeFileSync(path.join(folder,'layout.pdf'),Buffer.from(pdf.data,'base64'))
 console.log('Network calls',net,'JS errors',problems);assert.equal(net.length,0);assert.equal(problems.length,0)
 console.log("QA OK")
 await cdp('Browser.close').catch(()=>{})
} catch(e) {console.log(e.message); process.exitCode=1} finally {
 if(socket)socket.close()
 await delay(200)
 if(browser.exitCode===null)browser.kill()
}
