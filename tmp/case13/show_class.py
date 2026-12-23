from archive import read_maps,row_data
from pictures import *

PICKS=[("2009_004095","dog"),("2010_002701","cow"),("2009_002519","chair"),("2008_000107","sofa")]
FILENAME="01_整图分类_补回与误报.png"

def class_gallery():
    records=read_maps()
    cw,ch=686,297
    canvas=plate("图像分类：同一张图，哪些类别被补回，哪些被误报",
                 "留出集实图 · 每例列出全部可评分的阳性类别 · 原权重启用联合推理后，四例都已得到与最优配置相同的分类判定",740)
    d=ImageDraw.Draw(canvas)
    for i,(id,name) in enumerate(PICKS):
        x,y=17+i%2*(cw+13),113+i//2*(ch+12)
        d.rounded_rectangle((x,y,x+cw,y+ch),radius=12,fill="white",outline=BORDER,width=1)
        rec=records[id]; rr=row_data(rec,name)
        labels={k:"、".join(ZH[c] for c in VOC if row_data(rec,c)["truth"] and row_data(rec,c)[k]==1) or "无" for k in ("truth","B","J","E")}
        better=rr["truth"]==1
        assert rr["B"]==False and rr["E"]==True and labels["J"]==labels["E"]
        assert (labels["truth"]==labels["E"])==better and (labels["truth"]==labels["B"])!=better
        txt(d,(x+16,y+15),("补回" if better else "新增误报")+" · "+ZH[name],25,UP if better else DOWN,True)
        txt(d,(x+cw-161,y+20),id,18,MUTED)
        paste_fit(canvas,original(id),(x+14,y+63,304,208))
        tx=x+330
        for j,(k,label) in enumerate([("truth","标注"),("B","基线"),("E","最优")]):
            txt(d,(tx,y+70+43*j),label,18,MUTED)
            txt(d,(tx+60,y+68+43*j),labels[k],23,INK,True)
        txt(d,(tx,y+208),"最优模型对"+ZH[name]+"的原始分数",17,MUTED)
        txt(d,(tx,y+239),f"整图 {rr['p']:.3f}    最高框 {rr['box']:.3f}",19,INK)
    OUT.mkdir(exist_ok=True)
    canvas.save(OUT/FILENAME,optimize=True)

if __name__=="__main__":
    class_gallery()
