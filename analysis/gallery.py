"""Generate contact sheets by plotting the saved YOLO annotations in source coordinates."""
import csv
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import patheffects as pe
from math import ceil
import shutil
ROOT=Path(__file__).resolve().parents[1]
DS=ROOT/'dataset'
OUT=DS/'gallery'
OUT.mkdir(exist_ok=True)
EX=DS/'examples'
EX.mkdir(exist_ok=True)
with (DS/'sources.csv').open() as f:
    rows=list(csv.DictReader(f))
categories=['original','background','mirror','motion','crop0','crop1','crop2']
palette={'train':'#77e4c5','val':'#a3c8ff','test':'#f8ce75'}
order=['train','val','test']
rows.sort(key=lambda r:(categories.index(r['variant']),order.index(r['split']),r['image']))
def plot(fig,r,x,y,w,h,caption):
    p=DS/'images'/r['split']/r['image']
    label=DS/'labels'/r['split']/p.with_suffix('.txt').name
    with Image.open(p) as im:
        im.thumbnail((int(w*1.25),int(h*1.25)),Image.Resampling.LANCZOS)
        a=fig.add_axes((x/fig.bbox.width,y/fig.bbox.height,w/fig.bbox.width,h/fig.bbox.height))
        a.imshow(im,interpolation='bilinear',extent=(0,im.width,0,im.height))
        a.set_xlim(0,im.width);a.set_ylim(0,im.height);a.axis('off')
        for line in label.read_text().splitlines():
            if not line.strip():continue
            _,cx,cy,bw,bh=map(float,line.split())
            rect=Rectangle(((cx-bw/2)*im.width,(1-cy-bh/2)*im.height),bw*im.width,bh*im.height,
                           edgecolor='#54ffb1',fill=False,linewidth=1.6)
            rect.set_path_effects([pe.Stroke(linewidth=2.9,foreground='#123f38'),pe.Normal()])
            a.add_patch(rect)
    fig.text(x/fig.bbox.width,(y+h+8)/fig.bbox.height,caption,color=palette[r['split']],size=10,weight='medium')
def page(num,subset):
    w=1700;h=104+ceil(len(subset)/4)*267
    fig=plt.figure(figsize=(w/100,h/100),dpi=100,facecolor='#111f31')
    fig.text(25/w,1-39/h,'Стрелочные переводы    /    разметка CVAT и её преобразования',size=17,weight='bold',color='white')
    fig.text(25/w,1-68/h,'Слева указан номер в index.csv. Справа указаны выборка, вариант и число эталонных рамок.',size=11,color='#c1d9e8')
    fig.text(1-26/w,1-44/h,f'{num:02d} / {ceil(len(rows)/40)}',ha='right',size=16,color='#77e4c5')
    for j,r in enumerate(subset):
        k=40*(num-1)+j+1
        plot(fig,r,24+(j%4)*417,h-340-(j//4)*267,402,226,f"{k:04d}    {r['split']}    /    {r['variant']}    /    {r['boxes']}")
    fig.savefig(OUT/f'{num:02d}.jpg',pil_kwargs={'quality':84,'optimize':True})
    plt.close(fig)
def examples():
    # Box coordinates are plotted directly from the annotation TXT files.
    original=[r for r in rows if r['variant']=='original']
    rail=next(r for r in original if '01.25.05.543' in r['image'] and r['image'].endswith('007.jpg'))
    tram=next(r for r in original if r['image'].startswith('003-') and int(r['boxes'])>0)
    multi=next(r for r in original if int(r['boxes'])==2)
    mirrored=next(r for r in rows if r['variant']=='mirror' and r['source']==multi['image'])
    fig=plt.figure(figsize=(15.4,6.25),dpi=100,facecolor='#111f31')
    fig.text(.017,.93,'Разметка участков схождения и расхождения путей',fontsize=19,weight='bold',color='white')
    fig.text(.017,.875,'Зелёный контур показывает эталонную рамку класса rail_switch. Последние два кадра образуют пару.',fontsize=12,color='#c1d9e8')
    for i,(r,title,x,width,height,y) in enumerate([(tram,'Трамвайный путь',25,266,465,26),(rail,'Железнодорожный путь',310,615,465,26),
     (multi,'Две стрелки',942,575,209,279),(mirrored,'Отражение и пересчёт рамок',942,575,209,26)],1):
        plot(fig,r,x,y,width,height,title)
        p=DS/'images'/r['split']/r['image'];txt=DS/'labels'/r['split']/p.with_suffix('.txt').name
        for f in (p,txt):shutil.copyfile(f,EX/f.name)
    fig.savefig(DS/'examples.jpg',pil_kwargs={'quality':92,'optimize':True});plt.close(fig)
    sample=EX/'README.md'
    sample.write_text('# Примеры разметки\n\n![Эталонные рамки](../examples.jpg)\n\nОригинал и нормированные координаты лежат рядом. Эти файлы повторяют примеры из основной версии и не увеличивают число обучающих кадров.\n\n'+'\n'.join(f'- [{r["image"]}]({r["image"]}) · [координаты]({Path(r["image"]).stem}.txt)' for r in (tram,rail,multi,mirrored))+'\n')
if __name__=='__main__':
    examples()
    data=[]
    for i,r in enumerate(rows):
        page_no=i//40+1
        data.append(dict(id=i+1,sheet=f'{page_no:02d}.jpg',row=i%40//4+1,column=i%4+1,
                         **{k:r[k] for k in ('split','image','variant','boxes')}))
    with (OUT/'index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    md='# Разметка всех 1 915 изображений\n\nВыберите диапазон номеров для просмотра. В [указателе](index.csv) у каждого изображения есть имя, лист, строка и столбец. Нумерация с единицы. Внутри листа кадры идут слева направо. Фоновые кадры остаются без рамок. Эти листы предназначены для просмотра.\n\n| Кадры | Выборка | Вариант | Рамки |\n|---|---|---|---:|\n'
    for i in range(0,len(rows),40):
        n=i//40+1
        chunk=rows[i:i+40]
        page(n,chunk)
        md+=f'| [{i+1:04d}–{i+len(chunk):04d}]({n:02d}.jpg) | '+', '.join(dict.fromkeys(r['split'] for r in chunk))+' | '+', '.join(dict.fromkeys(r['variant'] for r in chunk))+' | '+str(sum(int(r['boxes']) for r in chunk))+' |\n'
    (OUT/'README.md').write_text(md)
