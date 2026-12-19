"""Replot measured scores and box coordinates. Input images are unmodified."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches, patheffects as pe
from matplotlib.ticker import FuncFormatter
import json, csv, shutil
import numpy as np
root = Path(__file__).resolve().parents[1]
src = root / 'analysis' / 'data'
out = root / 'figures'
out.mkdir(exist_ok=True)
images = root / 'dataset' / 'images' / 'test'
for name, prefix in [('tram','011-*frame_006.jpg'),('rail','012-*seg27_frame_014.jpg')]:
    hits = sorted(images.glob(prefix))
    assert len(hits)==1, hits
    shutil.copyfile(hits[0], out / (name+'.jpg'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.linewidth':.6,'pdf.fonttype':42,
                     'xtick.major.size':2,'ytick.major.size':2,'axes.spines.top':False,'axes.spines.right':False})
names = ['YOLO26n','RT-DETR-L']
colors=['#115786','#ac3c05']
fig, ax = plt.subplots(figsize=(3.42,1.81))
fig.subplots_adjust(left=.121,bottom=.233,right=.974,top=.89)
for idx, tag in enumerate(['yolo26n','rtdetr-l']):
    vals = list(csv.DictReader((src/'base'/(tag+'_thresholds.csv')).open()))
    x, y = zip(*[(float(r['conf']), float(r['F05'])) for r in vals])
    i = np.argmax(y)
    ax.plot(x,y,marker=['o','s'][idx],markersize=2.6,linestyle=['-','--'][idx],color=colors[idx],lw=1.1,label=names[idx])
    ax.plot(x[i],y[i],'o',ms=5.3,mec=colors[idx],mfc='white',mew=1.4)
    ax.annotate(f'{x[i]:.2f}'.replace('.',','),(x[i],y[i]),xytext=(0,6),ha='center',color=colors[idx],weight='bold',textcoords='offset points')
ax.grid(axis='y',color='0.86',lw=.5)
ax.set(xlim=(.022, .978),ylim=(-.04,1.0),xlabel='Порог уверенности',ylabel='',xticks=[.05,.2,.35,.5,.65,.8,.95],yticks=[0,.2,.4,.6,.8,1])
ax.text(-.083,1.045,'F$_{0,5}$',transform=ax.transAxes, ha='center')
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:.2f}'.replace('.',',')))
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'.replace('.',',')))
ax.legend(loc='lower left',frameon=True,fontsize=7.1,framealpha=.97,ncol=1,edgecolor='none',handlelength=2.4)
fig.savefig(out/'thresholds.pdf',metadata={'CreationDate':None}); plt.close(fig)
rows=json.loads((src/'example.json').read_text())
img=plt.imread(images/rows[0]['image'])
height,width=img.shape[:2]
label = root/'dataset/labels/test'/(Path(rows[0]['image']).stem+'.txt')
cls,x,y,w,h = map(float,label.read_text().split())
a,b,c,d=(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height
def iou(l,t,r,u):
    ov=max(0,min(c,r)-max(a,l))*max(0,min(d,u)-max(b,t))
    return ov/((c-a)*(d-b)+(r-l)*(u-t)-ov)
fig,axes=plt.subplots(1,2,figsize=(3.44,1.83))
fig.subplots_adjust(right=.998,left=.002,bottom=0,top=.895,wspace=.028)
for idx,(row,ax) in enumerate(zip(rows,axes)):
    assert row['image']==rows[0]['image']
    ax.imshow(img)
    for box, match in zip(row['xyxy_score_class'],row['reference_matches'],strict=True):
        print(row['model'], round(box[4],5), round(iou(*box[:4]),5))
        assert abs(box[4]-match[0])<1e-4 and (iou(*box[:4])>=.5)==match[1]
    sel = [q for q in row['xyxy_score_class'] if q[4]>=[.50,.80][idx]]
    assert len(sel)==1
    x1,y1,x2,y2,score,_=sel[0]
    for xx,yy,xx2,yy2,co,ls,lw in [(x1,y1,x2,y2,'#ffb937','-',1.6),(a,b,c,d,'white',(0,(3,2)),1.0)]:
        ar = patches.Rectangle((xx,yy),xx2-xx,yy2-yy,fill=False,lw=lw,ec=co,ls=ls)
        ar.set_path_effects([pe.Stroke(linewidth=lw+1,foreground='#111b2c'),pe.Normal()])
        ax.add_patch(ar)
    ax.set_xlim(300,882);ax.set_ylim(720,160)
    ax.set_title(names[idx]+'   '+f'{score:.3f}'.replace('.',','),size=7.5,pad=3,fontweight='bold')
    ax.set_axis_off()
fig.savefig(out/'predictions.pdf',dpi=340,metadata={'CreationDate':None});plt.close(fig)
