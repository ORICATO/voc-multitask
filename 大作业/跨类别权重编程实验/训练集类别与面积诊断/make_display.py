"""Recount all 60 class/size cells from raw training records and draw the diagnostic figure."""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager


NAMES = dict(aeroplane="飞机", bicycle="自行车", bird="鸟", boat="船", bottle="瓶子", bus="公交车",
             car="汽车", cat="猫", chair="椅子", cow="牛", diningtable="餐桌", dog="狗", horse="马",
             motorbike="摩托车", person="人", pottedplant="盆栽", sheep="羊", sofa="沙发", train="火车", tvmonitor="电视显示器")
SIZES = dict(small="小（<5%）",medium="中（5% 至 <20%）",large="大（≥20%）")


def load(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def size(value):
    n=float(value)
    if not 0 < n <= 1:
        raise ValueError(f"Unusable area {n}")
    return "small" if n < .05 else "medium" if n < .20 else "large"


def rate(numerator,denominator):
    return "" if not denominator else round(100*numerator/denominator,4)


def count(raw):
    cls=load(raw/"cls.csv")
    det=load(raw/"det.csv")
    seg=load(raw/"seg.csv")
    verified={(r["class_name"],r["area"]):r for r in load(raw/"analysis/class_area.csv") if r["split"]=="full"}
    table=[]
    for name,cn in NAMES.items():
        for area,cn_area in SIZES.items():
            positives=[r for r in cls if r["class_name"]==name and int(r["label"])==1 and size(r["max_box_frac"])==area]
            boxes=[r for r in det if r["class_name"]==name and size(r["area_frac"])==area]
            masks=[r for r in seg if r["class_name"]==name and size(r["area_frac"])==area and int(r["gt_px"])>0]
            npos,nbox=len(positives),len(boxes)
            misses=sum(int(r["miss"]) for r in positives)
            loc,nocover,competition,matched=(sum(r["status"]==key for r in boxes) for key in ("localization","uncovered","competition","matched"))
            pixels,bg,correct,other=(sum(int(r[key]) for r in masks) for key in ("gt_px","bg_px","correct_px","wrong_fg_px"))
            images=[len({r["image_id"] for r in group}) for group in (positives,boxes,masks)]
            reference=verified[name,area]
            vals=(npos,misses,nbox,loc,nocover,competition,matched,pixels,bg,other,correct,*images)
            keys=("cls_positive","cls_misses","det_objects","det_localization","det_uncovered","det_competition",
                  "det_matched","seg_px","seg_bg_px","seg_wrong_fg_px","seg_correct_px","cls_image_n","det_image_n","seg_image_n")
            assert vals==tuple(int(reference[k]) for k in keys)
            assert nbox==matched+nocover+competition+loc and pixels==bg+correct+other
            table.append({"类别":cn,"VOC类别":name,"目标框面积占原图比例":cn_area,
                          "分类正类图数":images[0],"分类正类图像类别对数":npos,"分类漏识别数":misses,"分类漏识别率(%)":rate(misses,npos),
                          "检测有标注框的图数":images[1],"检测真实框数":nbox,"检测匹配框数":matched,
                          "检测定位偏差框数":loc,"检测定位偏差率(%)":rate(loc,nbox),"检测无邻近同类框数":nocover,
                          "检测匹配竞争框数":competition,"检测未匹配总数":nbox-matched,"检测未匹配率(%)":rate(nbox-matched,nbox),
                          "分割有归属像素的图数":images[2],"分割有归属像素的框数":len(masks),"可唯一归属的前景像素数":pixels,
                          "前景错判背景像素数":bg,"前景错判背景率(%)":rate(bg,pixels),"前景错判其他前景像素数":other,
                          "正确前景像素数":correct})
    return table


def figure(table,dest):
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
                         "axes.unicode_minus":False,"font.size":11})
    fig,axes=plt.subplots(1,2,figsize=(10.1,10.8),dpi=175)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=.144,right=.972,top=.835,bottom=.168,wspace=.27)
    fig.text(.055,.949,"目标面积与两类错误",fontsize=25,weight="bold",color="#1D2938")
    fig.text(.055,.913,"第 21 轮模型  ·  1,258 张训练原图  ·  原生推理",fontsize=12,color="#424e59")
    specs=[("同类框定位偏差率","检测定位偏差率(%)","检测有标注框的图数","#8F330E"),
           ("前景像素错判背景率","前景错判背景率(%)","分割有归属像素的图数","#145F69")]
    for ax,(title,metric,image_key,color) in zip(axes,specs):
        numbers=np.array([float(r[metric]) if r[metric]!="" else np.nan for r in table]).reshape(20,3)
        support=np.array([r[image_key] for r in table]).reshape(20,3)
        cmap=colors.LinearSegmentedColormap.from_list("diagnostic",["#f5f6f7",color])
        cmap.set_bad("#eeeeee")
        # Each panel has its own scale; every reported numeric value remains unclipped.
        upper=float(np.nanmax(numbers))
        ax.imshow(numbers,cmap=cmap,aspect="auto",vmin=0,vmax=upper,interpolation="nearest")
        ax.set_title(title+"（%）",fontsize=14,weight="bold",loc="left",pad=16,color="#1D2938")
        ax.set_xticks(range(3),["小","中","大"]);ax.xaxis.tick_top()
        ax.set_yticks(range(20),list(NAMES.values()))
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(np.arange(-.5,3),minor=True);ax.set_yticks(np.arange(-.5,20),minor=True)
        ax.grid(which="minor",color="white",linewidth=1.05);ax.tick_params(which="minor",length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        for (i,j),val in np.ndenumerate(numbers):
            low=support[i,j]<10
            label="—" if np.isnan(val) else f"{val:.1f}"+(" *" if low else "")
            ax.text(j,i,label,ha="center",va="center",fontsize=8.9,
                    color="white" if val > upper*.62 else "#26323a")
    fig.text(.055,.110,"小 < 5%     中 5% 至 < 20%     大 ≥ 20%      ·      * 表示该格少于 10 张图，— 表示无可计算分母。",fontsize=10,color="#26323a")
    fig.text(.055,.078,"面积为真实框面积占原图的比例。定位偏差以全部真实框为分母，同类预测的最大 IoU 在 [0.1, 0.5) 内。",fontsize=9.4,color="#42505a")
    fig.text(.055,.047,"分割以可唯一归属到一个同类真实框的前景像素为分母。颜色深浅在每个面板内独立对应该指标的数值。",fontsize=9.4,color="#42505a")
    fig.savefig(dest,facecolor="white");plt.close(fig)


if __name__=="__main__":
    raw=Path(sys.argv[1])
    output=Path(__file__).parent
    table=count(raw)
    with (output/"逐类别与目标面积三类错误统计.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys());writer.writeheader();writer.writerows(table)
    figure(table,output/"逐类别与目标面积误差图.png")
    print("Verified",len(table),"rows against independently aggregated class-area records.")
