"""Reproduce the paper's tables from archived detections; no network, weights or GPU."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'analysis' / 'data'
DS = ROOT / 'dataset'
OUT = ROOT / 'analysis' / 'results'
OUT.mkdir(exist_ok=True)
if not __debug__:
    raise RuntimeError('Run without -O so that verification is enabled.')


def save(name, table):
    pd.DataFrame(table).to_csv(OUT / (name + '.csv'), index=False, float_format='%.10g')


def audit(manifest):
    s = pd.read_csv(DS / 'sources.csv')
    s['clip'] = s.source.str.split('_frame_').str[0]
    assert s.image.is_unique and s.sha256.is_unique
    assert s.groupby('clip').split.nunique().max() == 1
    assert s.groupby('source').split.nunique().max() == 1
    assert set(s[s.variant=='original'].image) == set(manifest.index)
    assert (s[s.split!='train'].variant=='original').all()
    assert s.variant.value_counts().to_dict()==dict(original=648, background=38, mirror=387, motion=387, crop0=387, crop1=34, crop2=34)
    assert set(s.source) == set(s[s.variant.isin(['original','background'])].image)
    sums=[]
    label_hashes=[]
    for part in ('train','val','test'):
        group=s[s.split==part]
        names=set(group.image)
        assert names=={p.name for p in (DS/'images'/part).glob('*.jpg')}
        assert {Path(f).stem for f in names}=={p.stem for p in (DS/'labels'/part).glob('*.txt')}
        for r in group.itertuples():
            jpg=DS/'images'/part/r.image
            txt=DS/'labels'/part/(jpg.stem+'.txt')
            assert sha256(jpg.read_bytes()).hexdigest()==r.sha256, jpg
            with Image.open(jpg) as img:
                size=img.size
                assert img.format=='JPEG' and min(size)>0
                img.load()
            if r.variant=='original':
                m=manifest.loc[r.image]
                assert (r.split,r.boxes,r.clip,*size)==(m.split,m.boxes,m['clip'],m.width,m.height)
            elif r.variant=='background':
                assert r.boxes==0
            else:
                assert r.boxes==manifest.loc[r.source].boxes
            boxes=[line.split() for line in txt.read_text().splitlines() if line.strip()]
            assert len(boxes)==r.boxes
            for b in boxes:
                assert len(b)==5 and b[0]=='0',txt
                x,y,w,h=map(float,b[1:])
                assert w>0 and h>0 and min(x-w/2,y-h/2)>=-1e-6 and max(x+w/2,y+h/2)<=1+1e-6,txt
            label_hashes.append(dict(split=part,label=txt.name,sha256=sha256(txt.read_bytes()).hexdigest()))
        sums.append(dict(split=part,clips=group['clip'].nunique(),inputs=group.source.nunique(),
                         images=len(group),boxes=group.boxes.sum(),empty=(group.boxes==0).sum()))
    assert [r['images'] for r in sums]==[1654,86,175]
    assert [r['boxes'] for r in sums]==[1460,82,182]
    assert [r['clips'] for r in sums]==[61,15,20]
    assert [r['empty'] for r in sums]==[218,9,7]
    assert [r['inputs'] for r in sums]==[425,86,175]
    save('dataset',sums)
    save('label_hashes',label_hashes)
    print(pd.DataFrame(sums).to_string(index=False))


def f05(counts):
    t,p,n=np.moveaxis(np.asarray(counts),-1,0)
    denom=5*t+4*p+n
    return np.divide(5*t,denom,where=denom>0,out=np.zeros_like(denom,dtype=float))


def count_per_frame(frames, threshold):
    values=[]
    for scores,n in zip(frames.scores,frames.objects):
        hits=[int(hit) for score,hit in json.loads(scores) if score>=threshold]
        t=sum(hits)
        assert 0<=t<=n
        values.append([t,len(hits)-t,n-t])
    return np.array(values)


def evaluate(m):
    # Shared clip samples across all models and both operating points.
    clips=sorted(m['clip'].unique())
    assert len(clips)==20 and len(m)==175 and m.boxes.sum()==182
    draws=np.random.default_rng(42).integers(0,len(clips),size=(20000,len(clips)))
    pilot=['yolo11s_control','yolo11s_aug','yolo11s_extended','yolo11n_extended']
    main=['yolo26n','rtdetr-l']
    boots={}; counts=[]; results=[]; experiments=[]; cross=[]
    for stage,tags in [('pilot',pilot),('base',main),('fine',main)]:
        path=DATA/stage
        ref=pd.read_csv(path/'comparison.csv')
        for tag in tags:
            frames=pd.read_csv(path/(tag+'_frames.csv')).set_index('image').sort_index()
            assert frames.index.equals(m.index) and (frames.objects==m.boxes).all()
            grid=pd.read_csv(path/(tag+'_thresholds.csv'))
            assert np.allclose(grid.conf,np.arange(1,20)/20) and np.all(grid.TP+grid.FN==82)
            assert np.allclose(grid.F05,f05(grid[['TP','FP','FN']].to_numpy()))
            best=grid.sort_values(['F05','recall'],ascending=False,kind='stable').iloc[0]
            log=pd.read_csv(path/tag/'results.csv')
            peak=log.loc[log['metrics/mAP50-95(B)'].idxmax()]
            key=stage+'_'+tag
            experiments.append(dict(model=key,epochs=len(log),peak_epoch=int(peak.epoch),
                       val_peak_mAP50_95=peak['metrics/mAP50-95(B)'],val_threshold=best.conf,
                       val_F05=best.F05,val_precision=best.precision,val_recall=best.recall))
            rows=ref[ref.model==tag]
            assert set(rows.setting)=={'fixed','tuned'}
            for row in rows.itertuples():
                q=.25 if row.setting=='fixed' else best.conf
                assert np.isclose(q,row.conf) and np.isclose(best.F05,row.val_F05)
                a=count_per_frame(frames,q)
                t,p,n=a.sum(0)
                assert [t,p,n]==[row.TP,row.FP,row.FN]
                assert np.allclose([t/(t+p),t/(t+n),f05(a.sum(0))],[row.precision,row.recall,row.F05])
                x=np.array([a[m['clip']==c].sum(0) for c in clips])
                rep=f05(x[draws].sum(1)); obs=float(f05(x.sum(0)))
                boots[key,row.setting]=(obs,rep)
                for c,z in zip(clips,x):
                    counts.append([key,row.setting,c,*z])
                results.append([key,row.setting,q,t,p,n,row.precision,row.recall,obs,
                                *np.quantile(rep,[.025,.975]),row.mAP50,row.mAP50_95,*a[m.height>m.width].sum(0)])
            if stage!='pilot':
                for q in ([.8,.9] if tag=='rtdetr-l' else [.5,.6]):
                    a=count_per_frame(frames,q)
                    cross.append([stage,tag,q,*a.sum(0),float(f05(a.sum(0))),*a[m.height>m.width].sum(0)])
    save('training',experiments)
    save('clips',pd.DataFrame(counts,columns='model setting clip TP FP FN'.split()))
    save('cross',pd.DataFrame(cross,columns='stage model threshold TP FP FN F05 portrait_TP portrait_FP portrait_FN'.split()))
    table=pd.DataFrame(results,columns='model setting threshold TP FP FN P R F05 low high mAP50 mAP50_95 portrait_TP portrait_FP portrait_FN'.split())
    save('summary',table)
    print(table.iloc[:,0:9].round(4).to_string(index=False))
    chosen={}
    for tag in main:
        chosen[tag]=max((e for e in experiments if e['model'].endswith('_'+tag)),key=lambda e:e['val_F05'])['model']
    assert chosen=={'rtdetr-l':'fine_rtdetr-l','yolo26n':'base_yolo26n'}
    pairs=[('base_rtdetr-l','base_yolo26n'),('fine_rtdetr-l','fine_yolo26n'),
           (chosen['rtdetr-l'],chosen['yolo26n']),('fine_rtdetr-l','base_rtdetr-l'),
           ('fine_yolo26n','base_yolo26n'),('pilot_yolo11s_aug','pilot_yolo11s_control'),
           ('pilot_yolo11s_extended','pilot_yolo11s_aug')]
    contrasts=[]
    for left,right in pairs:
        deltas={}
        for op in ('fixed','tuned'):
            a,b=boots[left,op]; c,d=boots[right,op]
            deltas[op]=(a-c,b-d)
        x,y=deltas['tuned']; u,v=deltas['fixed']
        deltas['tuned_minus_fixed']=(x-u,y-v)
        for op,(value,reps) in deltas.items():
            contrasts.append([left,right,op,value,*np.quantile(reps,[.025,.975])])
    paired=pd.DataFrame(contrasts,columns='first second setting delta low high'.split())
    save('contrasts',paired)
    print(paired.iloc[:9].round(5).to_string(index=False))


def video_counts():
    # Scores only. No video frames are part of the training or evaluation set.
    s=pd.read_csv(DATA/'video_scores.csv')
    assert np.array_equal(s.frame,np.arange(14279))
    rows=[]
    for stage,q in [('base',.8),('fine',.9)]:
        z=s[stage+'_max']
        rows.append(dict(stage=stage,at_080=(z>=.8).sum(),at_090=(z>=.9).sum(),q=q,at_selected=(z>=q).sum()))
    assert [r['at_selected'] for r in rows]==[1268,1092]
    save('video',rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    manifest=pd.read_csv(DATA/'manifest.csv').set_index('image').sort_index()
    audit(manifest)
    evaluate(manifest[manifest.split=='test'])
    video_counts()
    print('Checks passed. Tables in analysis/results/.')
