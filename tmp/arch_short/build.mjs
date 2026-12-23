import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import {Presentation,PresentationFile,FileBlob} from '@oai/artifact-tool'
import sharp from 'sharp'
const dir=path.dirname(fileURLToPath(import.meta.url)), base=path.resolve(dir,'../..'), root=path.join(base,'最新模型_VOC_1214')
const doc=path.join(root,'模型结构图'), work=path.join(dir,'qa')
const skill=process.env.MYSKILL, imp=async n=>import(pathToFileURL(path.join(skill,'container_tools',n+'.mjs')).href)
const {makeSpeakerNotesParagraphs,finalizePresentation}=await imp('artifact_tool_utils')
const {defineLayoutSlot,fillLayoutSlot}=await imp('native_layout_slots')
const words=JSON.parse(await fs.readFile(path.join(dir,'copy.json'),'utf8'))
const font='Microsoft YaHei',fontPolicy={basis:'design',families:[font]},p=Presentation.create({slideSize:{width:1280,height:720}})
const ink='#102D41',muted='#465D70',teal='#006A70',navy=[ink,'#ECF2F6'],blue=['#204E9A','#E9F1FF'],orange=['#92400C','#FFF0DB'],green=['#006547','#E1F5EC'],purp=['#5F399A','#F0EAFB'],pink=['#8D2B51','#FCE9F0'],sea=[teal,'#DCF1EF'],dark=['#FFFFFF',ink],white='#FFFFFF'
const pos=(left,top,width,height)=>({left,top,width,height})
const style=(pt,col,bold=false,alignment='left')=>({typeface:font,fontFamily:font,fontSize:pt+'pt',color:col,bold,alignment,verticalAlignment:'middle',insets:{left:0,right:0,top:0,bottom:0},autoFit:'none',wrap:'none'})
const ms=p.masters.add('架构讲解'), lay=p.layouts.add('模块结构图')
lay.setParentLayoutId(ms.id)
const title=defineLayoutSlot(lay,{name:'Title',type:'title',index:0,position:pos(56,35,1170,70),style:style(32,ink,true)})
const sub=defineLayoutSlot(lay,{name:'Subtitle',type:'subtitle',index:1,position:pos(57,115,1168,51),style:style(18,muted)})
let sl
const no={width:0,fill:'none',style:'solid'}
function page(i){
 const a=words[i];sl=p.slides.add({layoutId:lay.id});sl.background.fill='#FFFFFF'
 for(const z of [a.title,a.subtitle])if(/[.。]$/.test(z))throw Error('heading')
 fillLayoutSlot(sl,title,a.title);fillLayoutSlot(sl,sub,a.subtitle)
 sl.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['建议时段 '+a.duration,...a.cues,'时间充裕时可补充以下例子。'+a.extra],sources:a.sources})
}
function block(x,y,w,h,t,pal=navy,pt=19,bold=true){
 const shape=sl.shapes.add({name:t.replaceAll('\n',' '),geometry:'rect',position:pos(x,y,w,h),fill:pal[1],line:no})
 shape.text=t;shape.text.style=style(pt,pal[0],bold,'center')
 return shape
}
function text(x,y,w,h,t,pt,col=ink,bold=false,align='left'){
 const z=sl.shapes.add({name:t.slice(0,20),geometry:'textbox',position:pos(x,y,w,h),fill:'none',line:no})
 z.text=t;z.text.style=style(pt,col,bold,align);return z
}
function link(a,b,tone=muted,dash=false,down=false){
 const kind=down? (a.position.left+a.position.width/2===b.position.left+b.position.width/2?'straight':'elbow'):(a.position.top+a.position.height/2===b.position.top+b.position.height/2?'straight':'elbow')
 return sl.shapes.connect(a,b,{kind,fromSide:down?'bottom':'right',toSide:down?'top':'left',line:{style:dash?'dashed':'solid',fill:tone,width:3},tail:{type:'triangle',width:'med',length:'med'}})
}
function pic(bytes,x,y,w,h,alt,jpeg=false){return sl.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:jpeg?'image/jpeg':'image/png',fit:'contain',alt,position:pos(x,y,w,h)})}
function takeaway(a,b,col=teal){
 text(56,555,1168,52,a,23,col,true)
 text(57,617,1166,49,b,17,muted)
}
const view=path.join(doc,'01_整体模型结构图.png')
const img=await fs.readFile(path.join(root,'复现数据/VOCdataset/trainval/trainval_images/2010_001908.jpg'))
const detail=async x=>sharp(view).extract({left:x*2,top:1660,width:400,height:300}).png().toBuffer()
const boxes=await detail(1030), mask=await detail(1650)
page(0)
pic(img,56,247,300,225,'图中近处的狗和左侧远处的行人',true)
const mark=text(57,488,298,48,'输入图像',18,muted,false,'center')
const bb=block(422,288,232,144,'共享骨干\n一次前向计算',dark,20)
const top=block(750,182,242,100,'多标签分类',blue,20)
const mid=block(750,310,242,100,'目标检测',orange,20)
const bot=block(750,438,242,100,'语义分割',green,20)
// Line endpoints stop short of the photograph, which is not an anchorable shape.
function straight(x,y,w,col){
 sl.shapes.add({geometry:'connector',kind:'straight',name:'数据流',position:pos(x,y,w,0),line:{style:'solid',fill:col,width:3},tail:{type:'triangle',width:'med',length:'med'}})
}
straight(363,360,52,muted)
link(bb,top,blue[0]);link(bb,mid,orange[0]);link(bb,bot,green[0])
text(1054,194,163,36,'狗   97.9%',18,blue[0],true,'center')
text(1054,234,163,36,'人   75.7%',18,green[0],true,'center')
pic(boxes,1056,300,160,120,'原图上的两个检测框')
pic(mask,1056,428,160,120,'蓝色为狗，绿色为行人')
for(const [y,c] of [[232,blue],[360,orange],[488,green]])straight(997,y,50,c[0])
takeaway('模型同时识别出近处的狗和远处的行人','验证样例 2010_001908 中，蓝色代表狗，绿色代表行人。')
page(1)
let input=block(56,273,213,122,'共享特征',dark,20)
let main=block(344,196,334,112,'主检测头\n预测四边距离分布',orange,19)
let aux=block(344,360,334,112,'辅助 FCOS\n在细网格上找小目标',orange,19)
let pool=block(756,273,202,122,'合并候选框',navy,19)
let roi=block(1036,273,188,122,'区域精修',purp,19)
link(input,main,orange[0]);link(input,aux,orange[0]);link(main,pool,orange[0]);link(aux,pool,orange[0]);link(pool,roi,purp[0])
takeaway('193 个小目标中，旧版命中 81 个，新版命中 104 个','在 700 张测试图上对比 E27C-R 与 VOC_1214，按 IoU ≥ 0.50 统计命中数。',orange[0])
page(2)
let a=block(56,195,220,108,'候选框',orange,20),b=block(56,365,220,108,'共享特征',sea,20)
let q=block(356,268,236,132,'区域精修模块\n提取局部特征',purp,19)
let u=block(675,178,252,88,'区域类别与质量',purp,18),v=block(675,290,252,88,'边界偏移量',purp,18),w=block(675,402,252,88,'局部掩膜',purp,18)
let tr=block(1005,178,219,88,'调整框分数',orange,18.5),md=block(1005,290,219,88,'修正框位置',orange,18.5),bt=block(1005,402,219,88,'补充分割轮廓',green,18.5)
link(a,q,purp[0]);link(b,q,purp[0]);link(q,u,purp[0]);link(q,v,purp[0]);link(q,w,purp[0]);link(u,tr,orange[0]);link(v,md,orange[0]);link(w,bt,green[0])
takeaway('加入补充分支和融合规则后，三项均值从 88.87% 升至 89.91%','在 315 张验证图上，比较同一模型的基础三头与完整输出。',purp[0])
page(3)
let sample=block(56,274,213,122,'同一张训练图',dark,19)
let teacher=block(347,194,323,115,'教师 RT-DETRv2-L\n冻结 COCO 预训练权重',pink,18)
let student=block(347,361,323,115,'学生 VOC_1214\n提取检测特征',sea,18.5)
let compare=block(754,274,210,122,'三个尺度\n对齐空间响应',navy,18)
let kd=block(1042,274,182,122,'蒸馏损失',purp,19)
link(sample,teacher,pink[0]);link(sample,student,teal);link(teacher,compare,pink[0],true);link(student,compare,teal);link(compare,kd,purp[0])
takeaway('使用检测蒸馏后，mAP50 从 83.71% 升至 84.71%','在训练集内部的三个开发折上，对比第 30 轮基础三头的平均检测成绩。')
for(let i=0;i<4;i++){
 let slide=p.slides.items[i]
 await fs.writeFile(path.join(work,'draft'+(i+1)+'.png'),new Uint8Array(await (await p.export({slide,format:'png',scale:1})).arrayBuffer()))
}
const draft=path.join(work,'candidate.pptx')
await (await PresentationFile.exportPptx(p)).save(draft)
if(process.argv[2]==='draft')process.exit(0)
const res=await finalizePresentation({workspaceDir:dir,candidatePath:draft,finalPath:path.join(dir,'export','slides.pptx'),requestedSlideCount:4,pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--cover-role','none'],coverOmissionRequestQuote:'我们在模型架构部分只有五到八分钟讲解时间，压缩一下模块详细结构图的内容',requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(work,'receipt.json')})
console.log('finalized',res?.finalPath)
