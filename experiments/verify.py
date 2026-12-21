"""Recount all 12 sets of detections at both operating points with the standard library."""
import csv, json, math
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT/'experiments'

def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def require(ok, label):
    if not ok: raise ValueError(f'Inconsistent input: {label}')

def metrics(t,p,n):
    return [t/(t+p) if t+p else 0.,t/(t+n),5*t/(5*t+4*p+n)]

def close(a,b):
    return math.isclose(float(a),float(b),abs_tol=1.e-6)

def main():
    test={r['image']:int(r['boxes']) for r in records(ROOT/'analysis/data/manifest.csv') if r['split']=='test'}
    require(len(test)==175 and sum(test.values())==182,'test')
    index=[]
    for group in ('yolo11','v3','base','fine'):
        old=group in ('yolo11','v3')
        folder=(EXP if old else ROOT/'analysis/data')/group
        reference=records(folder/'comparison.csv')
        for tag in dict.fromkeys(r['model'] for r in reference):
            model=folder/tag
            def table(name):
                return records(model/(name+'.csv') if old else folder/(tag+'_'+name+'.csv'))
            frames=table('frames')
            thresholds=table('thresholds')
            require(len(frames)==len(test) and {r['image']:int(r['objects']) for r in frames}==test,tag)
            require(len(thresholds)==19,tag)
            for i,r in enumerate(thresholds,1):
                tp,fp,fn=map(int,(r['TP'],r['FP'],r['FN']))
                require(close(r['conf'],i/20) and tp+fn==82,tag)
                require(all(close(r[k],v) for k,v in zip(('precision','recall','F05'),metrics(tp,fp,fn))),tag)
            best=max(thresholds,key=lambda r:(float(r['F05']),float(r['recall'])))
            rows={r['setting']:r for r in reference if r['model']==tag}
            require(set(rows)=={'fixed','tuned'},tag)
            log=records(model/'results.csv') if (model/'results.csv').is_file() else []
            if log:require([int(r['epoch']) for r in log]==list(range(1,len(log)+1)),tag)
            peak=max(log,key=lambda r:float(r['metrics/mAP50-95(B)'])) if log else {}
            for setting,q in [('fixed',.25),('tuned',float(best['conf']))]:
                row=rows[setting]
                require(close(row['conf'],q) and close(row['val_F05'],best['F05']),tag)
                t=p=n=bad=0
                for r in frames:
                    hits=[ok for score,ok in json.loads(r['scores']) if score>=q]
                    match=sum(hits); goals=test[r['image']]
                    require(match<=goals,tag)
                    t+=match;p+=len(hits)-match;n+=goals-match;bad+=int(bool(hits) and goals==0)
                require([t,p,n,bad]==[int(row[k]) for k in ('TP','FP','FN','background_frames_fp')],(group,tag,q,t,p,n,bad))
                require(all(close(row[k],v) for k,v in zip(('precision','recall','F05'),metrics(t,p,n))),(tag,setting))
                index.append(dict(stage=group,model=tag,imgsz=row.get('resolution',960),epochs=len(log) or '',
                    peak_epoch=peak.get('epoch',''),seconds=log[-1]['time'] if log else '',setting=setting,
                    conf=q,val_F05_at_conf=next(r['F05'] for r in thresholds if close(q,r['conf'])),
                    test_TP=t,test_FP=p,test_FN=n,test_precision=row['precision'],test_recall=row['recall'],
                    test_F05=row['F05'],test_mAP50=row['mAP50'],test_mAP50_95=row['mAP50_95']))
    runs=index[::2]
    require(len(index)==24 and sum(r['epochs'] or 0 for r in runs)==396,'coverage')
    with (EXP/'index.csv').open('w',newline='') as f:
        out=csv.DictWriter(f, fieldnames=index[0]);out.writeheader();out.writerows(index)
    print(len(index),'settings verified,',len(runs),'configurations,',sum(bool(r['epochs']) for r in runs),'training logs.')
if __name__=='__main__':main()
