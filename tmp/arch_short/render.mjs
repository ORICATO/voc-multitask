import fs from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {PresentationFile,FileBlob} from '@oai/artifact-tool'
const dir=path.dirname(fileURLToPath(import.meta.url)), fn=process.argv[2]||'slides.pptx'
let p=await PresentationFile.importPptx(await FileBlob.load(path.join(dir,'export',fn)))
for (let [i,s] of p.slides.items.entries()){
 for(let [name,scale] of [['final',1],['print',3]]){
    const pic=await p.export({slide:s,format:'png',scale})
    await fs.writeFile(path.join(dir,'qa',name+(i+1)+'.png'),new Uint8Array(await pic.arrayBuffer()))
 }
}
