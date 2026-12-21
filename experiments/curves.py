"""Draw the 11 val trajectories. No smoothing or interpolation across training stages."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib import rcParams
rcParams.update({'svg.hashsalt':'rail','svg.fonttype':'path','font.size':10,'font.family':'DejaVu Sans'})
root=Path(__file__).resolve().parents[1]
here=root/'experiments'
c1,c2,c3='#127361','#2465a8','#a14f13'
paths=[
 ('YOLO11s · контроль',here/'yolo11/yolo11s_control',c1),
 ('YOLO11s · аугментация',here/'yolo11/yolo11s_aug',c1),
 ('YOLO11s · с фонами',here/'yolo11/yolo11s_extended',c1),
 ('YOLO11n · с фонами',here/'yolo11/yolo11n_extended',c1),
 ('YOLO26n · V3',here/'v3/yolo26n',c2),
 ('YOLO26s · V3',here/'v3/yolo26s',c2),
 ('RT-DETR-L · V3',here/'v3/rtdetr-l',c2),
 ('YOLO26n · V4',root/'analysis/data/base/yolo26n',c3),
 ('RT-DETR-L · V4',root/'analysis/data/base/rtdetr-l',c3),
 ('YOLO26n · V4, дообучение',root/'analysis/data/fine/yolo26n',c3),
 ('RT-DETR-L · V4, дообучение',root/'analysis/data/fine/rtdetr-l',c3)]
fig,axes=plt.subplots(4,3,figsize=(13.8,9.3),sharey=True)
fig.subplots_adjust(left=.06,right=.974,bottom=.07,top=.847,wspace=.19,hspace=.74)
fig.text(.032,.945,'Как менялось качество на валидации',fontsize=20,weight='bold',color='#162f47')
fig.text(.032,.902,'mAP50–95 по эпохам   /   11 журналов обучения   /   396 эпох суммарно',color='#3f5c71',fontsize=13)
for ax,(label,folder,color) in zip(axes.flat,paths):
    with (folder/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    x=[int(r['epoch'])for r in rows];y=[float(r['metrics/mAP50-95(B)'])for r in rows]
    peak=y.index(max(y))
    ax.set_title(label,loc='left',size=11,color=color,pad=9,weight='bold')
    ax.plot(x,y,color=color,linewidth=1.6)
    ax.scatter([x[peak]],[y[peak]],s=45,edgecolors='white',linewidth=1,color=color,zorder=3)
    ax.set_ylim(0,.51);ax.set_xlim(1,len(x))
    ax.set_yticks([0,.2,.4],['0','0,2','0,4'])
    ax.xaxis.set_major_locator(FixedLocator([1,len(x)//2,len(x)]))
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ee')
    ax.spines[['left','right','top']].set_visible(False)
    ax.spines['bottom'].set_color('#ccd7de')
    ax.tick_params(length=0,pad=6,colors='#405870')
    ax.text(.99,.035,f'макс. {max(y):.3f}  ·  эпоха {x[peak]}'.replace('.',',').replace('макс,','макс.'),
            transform=ax.transAxes,color='#324e60',ha='right',va='bottom',size=9,
            bbox=dict(boxstyle='square,pad=0.16',facecolor='white',edgecolor='none',alpha=.92))
ax=axes.flat[-1];ax.axis('off')
ax.text(.01,.98,'Как читать графики',transform=ax.transAxes,weight='bold',color='#162f47',size=12)
ax.text(.01,.78,'Точка показывает максимум mAP50–95.\nШкала по вертикали общая. Длина оси\nэпох соответствует отдельному запуску.\nКаждая донастройка начинается\nс лучших базовых весов.',linespacing=1.35,transform=ax.transAxes,va='top',color='#405870',size=10)
fig.savefig(here/'curves.svg',metadata={'Date':None})
