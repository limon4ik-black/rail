"""Reconstruct a single YOLO dataset using local archives. No network or GPU."""
from pathlib import Path, PurePosixPath
from hashlib import sha256
from zipfile import ZipFile
from collections import Counter
import argparse, csv, io, random, math
ROOT = Path(__file__).resolve().parent
DS = ROOT / 'dataset'
SEG = ROOT / 'segmentation'
SETS = {
    'detection': (1654, 86, 175, 1724),
    'original': (387, 86, 175, 613),
    'pilot': (77, 9, 0, 93),
    'control': (1161, 86, 175, 1311),
    'aug': (1161, 86, 175, 1311),
    'extended': (1199, 86, 175, 1311),
    'seg-v1': (387, 86, 175, 1966),
    'seg-original': (387, 86, 175, 2154),
    'seg-v2': (1161, 86, 175, 4624),
    'seg-v3': (1500, 86, 175, 5843),
    'seg-v3.1': (1500, 86, 175, 5931),
}
def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check(ok, path):
    if not ok:
        raise ValueError(f'Check failed: {path}')

def save(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f'Existing file differs: {path}. Choose a new --out.')
        return
    with path.open('xb') as f:
        f.write(data)

def readpack(path, hashes):
    check(path.is_file() and sha256(path.read_bytes()).hexdigest()==hashes[path], path)
    with ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith("/"): continue
            rel = PurePosixPath(name)
            check(len(rel.parts)==3 and rel.parts[0] in ('images','labels','masks')
                  and rel.parts[1] in ('train','val','test') and '..' not in rel.parts
                  and rel.suffix in ('.jpg','.png','.txt') and '\\' not in name, name)
            yield rel,z.read(name)

def prepare(key, dest):
    seg = key.startswith('seg-')
    legacy = key in ('control','aug','extended')
    hashes = {ROOT/r['file']:r['sha256'] for r in rows(ROOT/'packs.csv')}
    def unpack(folder, glob, kinds=None, skip=frozenset()):
        paths = sorted(p for p in hashes if p.parent == folder and p.match(glob))
        check(paths, glob)
        for path in paths:
            for rel,data in readpack(path, hashes):
                if rel in skip or (kinds and rel.parts[0] not in kinds):continue
                save(dest,rel,data)
    def copy(path):
        save(dest,path.name,path.read_bytes())
    if key=='pilot':
        unpack(DS/'pilot/packs','*.zip')
        copy(DS/'pilot/manifest.csv')
    elif key=='detection':
        unpack(DS/'packs','*.zip')
        copy(DS/'sources.csv')
    else:
        unpack(DS/'packs','original-*.zip',{'images'})
        if seg:
            if key=='seg-v1':
                unpack(SEG/'v1','annotations.zip')
                copy(SEG/'v1/manifest.csv')
            else:
                omit=set()
                if key=='seg-v3.1':
                    for rel,data in readpack(SEG/'corrections/train.zip',hashes):
                        check(rel.parts[1]=='train' and rel.parts[0] in ('labels','masks'),rel)
                        save(dest,rel,data);omit.add(rel)
                types=['original-labels']
                if key!='seg-original':types+=['flip','light']
                if key in ('seg-v3','seg-v3.1'):types+=['roi']
                for prefix in types:unpack(SEG/'packs',prefix+'-*.zip',skip=omit)
                version={'seg-original':'v2-original','seg-v2':'v2','seg-v3':'.','seg-v3.1':'corrections'}[key]
                copy(SEG/version/'manifest.csv')
        else:
            unpack(DS/'v2','labels.zip')
            if legacy:
                reproduce_v3(key,dest)
                if key=='extended':unpack(DS/'packs','background-*.zip')
                copy(DS/'v3'/key/'manifest.csv')
            else:
                copy(DS/'v2/manifest.csv')
    yaml = 'train: images/train\nval: images/val\n'
    if key!='pilot':yaml+='test: images/test\n'
    yaml+='names: ['+('rail_in_switch' if seg else 'rail_switch')+']\n'
    if key=='detection':
        save(dest,'data.yaml',(DS/'data.yaml').read_bytes())
    else:
        save(dest,'data.yaml',yaml.encode())
    validate(key,dest)

def reproduce_v3(key,dest):
    # Recreate the earlier study with its original seed and manifest order.
    # JPEG bytes can differ between Pillow/libjpeg versions.
    if key!='control':
        from PIL import Image,ImageEnhance,ImageFilter
    rng=random.Random(42)
    for r in rows(DS/'v2/manifest.csv'):
        if r['split']!='train':continue
        rel=Path('images/train')/r['image']
        lab=Path('labels/train')/rel.with_suffix('.txt').name
        for kind in ('blur','light'):
            data=(dest/rel).read_bytes()
            if key!='control':
                with Image.open(io.BytesIO(data)) as im:
                    pic=im.convert('RGB')
                if kind=='blur':pic=pic.filter(ImageFilter.GaussianBlur(rng.uniform(.55,1.15)))
                else:
                    pic=ImageEnhance.Brightness(pic).enhance(rng.choice([.78,1.18]))
                    pic=ImageEnhance.Contrast(pic).enhance(rng.uniform(.85,1.15))
                buf=io.BytesIO()
                pic.save(buf,'JPEG',quality=rng.randint(80,94))
                data=buf.getvalue()
            save(dest,rel.with_name(kind+'_'+rel.name),data)
            save(dest,lab.with_name(kind+'_'+lab.name),(dest/lab).read_bytes())

def validate(key,dest):
    seg=key.startswith('seg-')
    records=rows(dest/('sources.csv' if key=='detection' else 'manifest.csv'))
    by_name={(r['split'],r['image']):r for r in records}
    orig={r['image']:r['sha256'] for r in rows(DS/'sources.csv') if r['variant'] in ('original','background')}
    check(len(records)==len(by_name),key)
    counts=Counter()
    for part in ('train','val','test'):
        images={f.name for f in (dest/'images'/part).glob('*.jpg')}
        check(images=={n for s,n in by_name if s==part},part)
        stems={Path(i).stem for i in images}
        check(stems=={p.stem for p in (dest/'labels'/part).glob('*.txt')},'labels/'+part)
        if seg:check(stems=={p.stem for p in (dest/'masks'/part).glob('*.png')},'masks/'+part)
        counts[part]=len(images)
        for name in images:
            r=by_name[part,name];path=dest/'images'/part/name
            digest=r.get('sha256') or orig.get(name)
            if digest:check(sha256(path.read_bytes()).hexdigest()==digest,path)
            label=dest/'labels'/part/path.with_suffix('.txt').name
            lines=[l.split() for l in label.read_text().splitlines() if l.strip()]
            check(len(lines)==int(r['polygons' if seg else 'boxes']),label)
            counts['objects']+=len(lines)
            for line in lines:
                check(line[0]=='0' and (len(line)>=7 and len(line)%2==1 if seg else len(line)==5),label)
                values=list(map(float,line[1:]))
                check(all(math.isfinite(x) and 0<=x<=1 for x in values),label)
                if not seg:
                    x,y,w,h=values
                    check(w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-6,label)
    check(tuple(counts[s] for s in ('train','val','test','objects'))==SETS[key],counts)
    print(key,dict(counts),dest/'data.yaml',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version',choices=SETS,nargs='?',default='detection')
    parser.add_argument('--out',type=Path,help='Output directory. Existing files are checked and never overwritten.')
    args=parser.parse_args()
    default=DS if args.version=='detection' else ROOT/'prepared'/args.version
    prepare(args.version,(args.out or default).resolve())
