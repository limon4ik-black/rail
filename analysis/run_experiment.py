"""Optional, explicit train/score entry point for the distributed V4 data.

The paper tables require only reproduce.py. This program is for NEW experiments.
Install the experiment version of Ultralytics separately and provide local weights.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Original V4 greedy matching and threshold calculation.
def measure(model, split, data, device):
    rows = []
    paths = sorted((data/"images"/split).glob("*.jpg"))
    for result in model.predict(source=str(paths[0].parent), imgsz=640, device=device, conf=.049,
                                iou=.5, verbose=False, stream=True, save=False):
        path = Path(result.path)
        label = (data/"labels"/split/path.name).with_suffix(".txt")
        gt = np.array([list(map(float,line.split()[1:])) for line in label.read_text().splitlines()]).reshape(-1,4)
        lower = gt[:,:2]-gt[:,2:]/2
        upper = gt[:,:2]+gt[:,2:]/2
        matched = np.zeros(len(gt),dtype=bool)
        hits = []
        for x,y,w,h,conf,cls in sorted(result.boxes.data.cpu().tolist(),key=lambda b:-b[4]):
            height,width = result.orig_shape
            a,b = np.array([x/width,y/height]),np.array([w/width,h/height])
            inter = np.maximum(0,np.minimum(b,upper)-np.maximum(a,lower)).prod(axis=1)
            overlap = inter/((upper-lower).prod(axis=1)+(b-a).prod()-inter+1e-12)
            overlap[matched] = 0
            ok = bool(len(gt) and overlap.max()>=.5)
            if ok:
                matched[overlap.argmax()] = True
            hits.append((conf,ok))
        rows.append((path.name,len(gt),hits))
    assert len(rows)==len(paths)
    return rows

def metrics(rows,threshold):
    tp=fp=fn=bg_fp=0
    for name,count,hits in rows:
        selected = [ok for score,ok in hits if score>=threshold]
        tp += sum(selected)
        fp += len(selected)-sum(selected)
        fn += count-sum(selected)
        bg_fp += int(count==0 and bool(selected))
    return dict(conf=threshold,TP=tp,FP=fp,FN=fn,background_frames_fp=bg_fp,
                precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                F05=1.25*tp/max(1.25*tp+fp+.25*fn,1e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "score"])
    parser.add_argument("model", choices=["yolo26n", "rtdetr-l"])
    parser.add_argument("stage", choices=["base", "fine"])
    parser.add_argument("--weights", type=Path, required=True, help="Local trusted .pt file")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix!=".pt":
        parser.error("Provide a trusted local .pt file")
    if args.out.exists():
        parser.error("Choose a new results directory")
    target=args.out.resolve()
    data=ROOT/"dataset"
    if target.is_relative_to(data) or target.is_relative_to(ROOT/"analysis"):
        parser.error("Use a folder outside the dataset and archived analysis")
    import yaml
    from ultralytics import YOLO, RTDETR
    cls = YOLO if args.model=="yolo26n" else RTDETR
    model=cls(str(args.weights.resolve()))
    settings=ROOT/"analysis"/"data"/args.stage/args.model/"settings.yaml"
    params=yaml.safe_load(settings.read_text())
    target.mkdir(parents=True,exist_ok=False)
    conf=yaml.safe_load((data/"data.yaml").read_text())
    conf["path"]=str(data)
    local_yaml=target/"data.yaml"
    local_yaml.write_text(yaml.safe_dump(conf))
    if args.mode=="train":
        keys="batch imgsz epochs patience optimizer lr0 lrf cos_lr warmup_epochs warmup_bias_lr seed workers amp mosaic close_mosaic scale translate degrees fliplr hsv_v".split()
        model.train(data=str(local_yaml),project=str(target),name="training",device=args.device,
                    **{k:params[k] for k in keys})
        return
    validation=measure(model,"val",data,args.device)
    sweep=[metrics(validation,i/100) for i in range(5,96,5)]
    best=max(sweep,key=lambda r:(r["F05"],r["recall"]))
    pd.DataFrame(sweep).to_csv(target/(args.model+"_thresholds.csv"),index=False)
    test=measure(model,"test",data,args.device)
    pd.DataFrame([dict(image=n,objects=c,scores=json.dumps(h)) for n,c,h in test]).to_csv(
        target/(args.model+"_frames.csv"),index=False)
    report=model.val(data=str(local_yaml),split="test",imgsz=640,batch=4,device=args.device,
                     project=str(target),name="ap",conf=.001,iou=.5,plots=False)
    summaries=[]
    for mode,q in [("fixed",.25),("tuned",best["conf"])]:
        summaries.append(dict(model=args.model,resolution=640,setting=mode,val_F05=best["F05"],
                              mAP50=float(report.box.map50),mAP50_95=float(report.box.map),
                              **metrics(test,q)))
    pd.DataFrame(summaries).to_csv(target/"comparison.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=="__main__":
    main()
