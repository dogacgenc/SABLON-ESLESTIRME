"""Sablon eslestirme odevi. Python 3, NumPy, OpenCV.
Kullanim: python sablon_eslestirme.py --data veri --out sonuclar
Dogru cevaplar sadece degerlendirmede kullanilir.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

METHODS = {
    "TM_SQDIFF": cv2.TM_SQDIFF,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "TM_CCORR": cv2.TM_CCORR,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
}
THRESHOLDS = [round(x / 100, 2) for x in range(50, 91, 5)]
LINE_X = 480
SPEED = 6.0  # Veri setinde belirtilen bant hizi (px/kare)
FINAL_THRESHOLD = 0.80
COLORS = {"dogru": (50, 220, 40), "bos": (0, 40, 230),
          "ters/egik": (0, 180, 255), "kusurlu": (230, 70, 220)}


def read_image(path, gray=False):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(img, text, p, color=(255, 255, 255), scale=.48):
    cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3,
                cv2.LINE_AA)
    cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                cv2.LINE_AA)


def best_position(score, method):
    mn, mx, pmin, pmax = cv2.minMaxLoc(score)
    return (pmin, mn) if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED) else (pmax, mx)


def heatmap(score, low_better=False):
    # Butun haritalarda kirmizi iyi; her harita kendi araliginda normalize.
    u = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX)
    if low_better:
        u = 255 - u
    return cv2.applyColorMap(u.astype(np.uint8), cv2.COLORMAP_TURBO)


def expected_state(p):
    if p["durum"] == "bos":
        return "bos"
    if p["durum"] == "kusurlu":
        return "kusurlu"
    if abs(p.get("aci_derece", 0)) > 3:
        return "ters/egik"
    return "dogru"


def pocket_centers():
    # Sabit 4x6 fiziksel fikstur duzeni; cevap etiketinden bagimsiz ROI.
    return [(i, j, 100 + 110*j, 100 + 110*i)
            for i in range(4) for j in range(6)]


def single_part(data, out, template):
    color = read_image(data / "fikstur_A.png")
    g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    h, w = template.shape
    gt = read_json(data / "fikstur_A_dogru_cevap.json")["cepler"]
    rows = []
    for name, method in METHODS.items():
        s = cv2.matchTemplate(g, template, method)
        (x, y), val = best_position(s, method)
        center = (x+w//2, y+h//2)
        nearest = min(gt, key=lambda p: math.dist(center, p["merkez_xy"]))
        dist = math.dist(center, nearest["merkez_xy"])
        state = expected_state(nearest)
        correct = state == "dogru" and dist <= 10
        img = color.copy()
        cv2.rectangle(img, (x,y), (x+w-1,y+h-1), (0,255,255), 3)
        cv2.circle(img, center, 4, (0,0,255), -1)
        hm = heatmap(s, method in (cv2.TM_SQDIFF,cv2.TM_SQDIFF_NORMED))
        cv2.drawMarker(hm,(x,y),(255,255,255),cv2.MARKER_CROSS,20,2)
        save_image(out / (name + "_harita.png"), hm)
        save_image(out / (name + "_konum.png"), img)
        rows.append(dict(method=name,x=x,y=y,cx=center[0],cy=center[1],
                         score=val,correct=bool(correct),
                         pocket=f"{nearest['satir']+1},{nearest['sutun']+1}",
                         state=state,distance=dist))
    write_csv(out/"tek_parca.csv", rows)
    return rows


def peak_candidates(score, threshold):
    # Esik + 3x3 yerel maksimum: ayni tepeyi yuzlerce kutuya donusturme.
    mask = (score >= threshold) & (score == cv2.dilate(score, np.ones((3,3),np.uint8)))
    ys, xs = np.where(mask)
    return [(int(x), int(y), float(score[y,x])) for y,x in zip(ys,xs)]


def nms(candidates, w, h, threshold, y_offset=0):
    kept = [(x,y,s) for x,y,s in candidates if s >= threshold]
    if not kept:
        return []
    boxes = [[x,y+y_offset,w,h] for x,y,s in kept]
    vals = [s for x,y,s in kept]
    # NMSBoxes score_threshold uses a strict comparison; >= already checked.
    indices = cv2.dnn.NMSBoxes(boxes, vals, float(threshold)-1e-6, .30)
    return [(boxes[int(k)], vals[int(k)]) for k in np.asarray(indices).reshape(-1)]


def rotation_bank(template):
    h,w = template.shape
    angles = np.arange(-180,180,2)
    rotated = np.stack([
        cv2.warpAffine(template,cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),float(a),1),
                       (w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        for a in angles
    ]).astype(np.float32).reshape(len(angles),-1)
    rotated -= rotated.mean(axis=1,keepdims=True)
    rotated /= np.maximum(np.linalg.norm(rotated,axis=1,keepdims=True),1e-9)
    return angles,rotated


def classify_pocket(g,x,y,template,bank):
    # Sabit merkezde geometri/kontrastla bosluk ve merkez deligi kontrolu.
    h,w = template.shape
    patch = g[y-h//2:y+h//2,x-w//2:x+w//2].astype(np.float32)
    yy,xx=np.indices(patch.shape)
    radius=np.hypot(xx-(w-1)/2,yy-(h-1)/2)
    spread=float(patch[radius<24].std())
    contrast=float(patch[(radius>12)&(radius<16)].mean()-patch[radius<5].mean())
    p=patch.ravel().copy()
    p-=p.mean()
    p/=max(float(np.linalg.norm(p)),1e-9)
    angles,rotated=bank
    similarity=rotated @ p
    k=int(np.argmax(similarity))
    angle=int(angles[k])
    # Mutlak parlaklik kullanmayan yerel fark ve dagilim.
    if spread < 12:
        state="bos"
    elif contrast < 20:
        state="kusurlu"
    elif abs(angle)>3:
        state="ters/egik"
    else:
        state="dogru"
    return state,angle,float(similarity[k]),spread,contrast


def fixture(data,out,template,name):
    color=read_image(data/f"fikstur_{name}.png")
    g=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
    h,w=template.shape
    score=cv2.matchTemplate(g,template,cv2.TM_CCOEFF_NORMED)
    candidates=peak_candidates(score,.6)
    gt=read_json(data/f"fikstur_{name}_dogru_cevap.json")["cepler"]
    truth={(p["satir"],p["sutun"]):expected_state(p) for p in gt}
    bank=rotation_bank(template)
    # Rapor iki esik icin ayni ham skor haritasini kullanir.
    detections={t:nms(candidates,w,h,t) for t in (.6,.8)}
    rows=[]
    for i,j,x,y in pocket_centers():
        roi=score[y-h//2-4:y-h//2+5,x-w//2-4:x-w//2+5]
        raw=float(roi.max())
        state,angle,multi,spread,contrast=classify_pocket(g,x,y,template,bank)
        hit={t:any(math.dist((b[0]+w/2,b[1]+h/2),(x,y))<=12
                   for b,s in detections[t]) for t in detections}
        rows.append(dict(row=i+1,col=j+1,cx=x,cy=y,score=raw,
                         nms06=hit[.6],nms08=hit[.8],pred=state,
                         expected=truth[(i,j)],angle=angle,rot_score=multi,
                         spread=spread,contrast=contrast))
    for threshold, det in detections.items():
        annotated=color.copy()
        for b,s in det:
            x,y,bw,bh=b
            cv2.rectangle(annotated,(x,y),(x+bw-1,y+bh-1),(0,255,255),2)
            label(annotated,f"{s:.2f}",(x,y-4),(0,255,255))
        save_image(out/f"fikstur_{name}_nms_{threshold:.1f}.png",annotated)
    annotated=color.copy()
    for r in rows:
        x,y=r["cx"],r["cy"]; col=COLORS[r["pred"]]
        cv2.rectangle(annotated,(x-34,y-34),(x+34,y+34),col,2)
        label(annotated,r["pred"],(x-34,y-40),col,.43)
    save_image(out/f"fikstur_{name}_sinif.png",annotated)
    write_csv(out/f"fikstur_{name}_cepler.csv",rows)
    stats={}
    for t,d in detections.items():
        key="nms06" if t==.6 else "nms08"
        stats[str(t)]={"box_count":len(d),"matched_pockets":sum(r[key] for r in rows),
                      "correct_upright":sum(r[key] and r["expected"]=="dogru" for r in rows),
                      "wrong_pocket":sum(r[key] and r["expected"]!="dogru" for r in rows)}
    return {"rows":rows,"stats":stats,"accuracy":sum(r["pred"]==r["expected"] for r in rows)}


# Madde 3: NumPy ile SSD ve ortalamasi cikarilmis NCC.
def window_sum(image,h,w):
    a=np.pad(image,((1,0),(1,0))).cumsum(0).cumsum(1)
    return a[h:,w:]-a[:-h,w:]-a[h:,:-w]+a[:-h,:-w]


def cross_corr(image,template):
    H,W=image.shape;h,w=template.shape
    # Sifir doldurulmus FFT korelasyonunun yalniz gecerli kismi.
    shape=(H+h-1,W+w-1)
    fi=np.fft.rfft2(image,s=shape,axes=(0,1))
    ft=np.fft.rfft2(template,s=shape,axes=(0,1))
    return np.fft.irfft2(fi*np.conj(ft),s=shape,axes=(0,1))[:H-h+1,:W-w+1]


def my_ssd(image,template):
    i=image.astype(np.float64);t=template.astype(np.float64)
    h,w=t.shape
    return np.maximum(window_sum(i*i,h,w)-2*cross_corr(i,t)+np.sum(t*t),0)


def my_ncc(image,template):
    i=image.astype(np.float64);t=template.astype(np.float64)
    h,w=t.shape;n=h*w
    t=t-t.mean()
    sums=window_sum(i,h,w)
    var=np.maximum(window_sum(i*i,h,w)-sums*sums/n,0)
    denom=np.sqrt(var*np.sum(t*t))
    if np.sum(t*t)<1e-12:
        return np.ones_like(var)
    result=np.divide(cross_corr(i,t),denom,out=np.zeros_like(var),where=denom>1e-12)
    return np.clip(result,-1,1)


def timed(func,repeat=3):
    times=[]
    for _ in range(repeat):
        start=perf_counter();result=func();times.append((perf_counter()-start)*1000)
    return result,float(np.median(times))


def own_methods(data,out,template):
    rows=[];pocket_scores=[]
    for name in ("A","B"):
        g=cv2.cvtColor(read_image(data/f"fikstur_{name}.png"),cv2.COLOR_BGR2GRAY)
        for method,fn,cvmethod in [
            ("SSD",my_ssd,cv2.TM_SQDIFF),("NCC",my_ncc,cv2.TM_CCOEFF_NORMED)
        ]:
            a,t1=timed(lambda:fn(g,template))
            b,t2=timed(lambda:cv2.matchTemplate(g,template,cvmethod))
            diff=np.abs(a-b.astype(np.float64))
            ap=np.unravel_index(np.argmin(a) if method=="SSD" else np.argmax(a),a.shape)
            bp=np.unravel_index(np.argmin(b) if method=="SSD" else np.argmax(b),b.shape)
            rows.append(dict(image=name,method=method,own_ms=t1,opencv_ms=t2,
                             mae=float(diff.mean()),max_abs=float(diff.max()),
                             relative_max=float(diff.max()/max(np.max(np.abs(b)),1e-12)),
                             own_xy=[int(ap[1]),int(ap[0])],cv_xy=[int(bp[1]),int(bp[0])]))
            save_image(out/f"fikstur_{name}_my_{method}.png",heatmap(a,method=="SSD"))
            h,w=template.shape
            gt=read_json(data/f"fikstur_{name}_dogru_cevap.json")["cepler"]
            for p in gt:
                if expected_state(p)!="dogru":continue
                x,y=p["merkez_xy"]; roi=a[y-h//2-4:y-h//2+5,x-w//2-4:x-w//2+5]
                v=float(roi.min() if method=="SSD" else roi.max())
                pocket_scores.append(dict(image=name,method=method,row=p["satir"]+1,
                                          col=p["sutun"]+1,value=v))
    write_csv(out/"my_karsilastirma.csv",rows)
    write_csv(out/"my_dogru_cep_skorlari.csv",pocket_scores)
    return {"rows":rows,"pocket_scores":pocket_scores}


# Madde 4-5: parca tespiti + kimlikli takip + soldan saga tek sayim.
class Tracker:
    def __init__(self):
        self.tracks={}
        self.next_id=1
        self.events=[]
    def update(self,det,frame_index):
        h=[]
        for box,score in det:
            x,y,w,hh=box
            h.append((x+w/2,y+hh/2,box,score))
        for k in list(self.tracks):
            if frame_index-self.tracks[k]["frame"]>12:
                del self.tracks[k]
        pairs=[]
        for k,tr in self.tracks.items():
            gap=frame_index-tr["frame"]
            for j,(x,y,box,s) in enumerate(h):
                distance=math.hypot(x-(tr["x"]+SPEED*gap),y-tr["y"])
                if distance<=22:
                    pairs.append((distance,k,j))
        used_t=set();used_d=set();assign={}
        for _,k,j in sorted(pairs):
            if k in used_t or j in used_d:continue
            used_t.add(k);used_d.add(j);assign[j]=k
        visible=[]
        for j,(x,y,box,s) in enumerate(h):
            if j not in assign:
                k=self.next_id;self.next_id+=1
                tr={"x":x,"y":y,"frame":frame_index,"counted":False,
                    "seen_left":x<LINE_X}
                self.tracks[k]=tr
            else:
                k=assign[j];tr=self.tracks[k]
                if tr["seen_left"] and not tr["counted"] and tr["x"]<LINE_X<=x:
                    gap=frame_index-tr["frame"]
                    # Arada eksik kare varsa dogrusal gecis zamani.
                    event_frame=tr["frame"]+math.ceil((LINE_X-tr["x"])*gap/(x-tr["x"]))
                    self.events.append(dict(frame=int(event_frame),id=k,x=x,y=y,score=s))
                    tr["counted"]=True
                tr["seen_left"] |= x<LINE_X
                tr.update(x=x,y=y,frame=frame_index)
            visible.append((k,box,s,tr["counted"]))
        return visible


def evaluate_events(events,gt):
    true=gt["gecisler"]
    pairs=[]
    for i,e in enumerate(events):
        for j,g in enumerate(true):
            dt=abs(e["frame"]-g["kare"])
            if dt<=5:pairs.append((dt,i,j))
    used_i=set();used_j=set();rows=[]
    matches={}
    for dt,i,j in sorted(pairs):
        if i in used_i or j in used_j:continue
        used_i.add(i);used_j.add(j);matches[i]=j
    for i,e in enumerate(events):
        j=matches.get(i)
        rows.append(dict(**e,expected_frame=(true[j]["kare"] if j is not None else None),
                         result=(true[j]["tur"] if j is not None else "unmatched")))
    tp=sum(r["result"]=="hedef" for r in rows)
    square=sum(r["result"]=="square" for r in rows)
    hexn=sum(r["result"]=="hex" for r in rows)
    unknown=sum(r["result"]=="unmatched" for r in rows)
    return dict(count=len(events),tp=tp,miss=gt["cizgiyi_gecen_hedef_parca"]-tp,
                square=square,hex=hexn,unmatched=unknown,events=rows,
                expected=gt["cizgiyi_gecen_hedef_parca"])


def video_experiment(data,out,name,template,fixture_template=None):
    cap=cv2.VideoCapture(str(data/f"konveyor_{name}.mp4"))
    if not cap.isOpened():raise IOError(name)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps=cap.get(cv2.CAP_PROP_FPS)
    thresholds=THRESHOLDS if name=="zor" else [FINAL_THRESHOLD]
    trackers={t:Tracker() for t in thresholds}
    wrong=Tracker() if fixture_template is not None else None
    h,w=template.shape
    # Bant ustundeki hareket eden nesneler icin sabit y ROI, tum x araligi.
    y0,y1=150,390
    video_path=out/f"konveyor_{name}_sayim.mp4"
    writer=cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not writer.isOpened():raise IOError(video_path)
    index=0
    snapshots=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            g=cv2.cvtColor(frame[y0:y1],cv2.COLOR_BGR2GRAY)
            score=cv2.matchTemplate(g,template,cv2.TM_CCOEFF_NORMED)
            candidates=peak_candidates(score,min(thresholds))
            visible=[]
            for t,tracker in trackers.items():
                v=tracker.update(nms(candidates,w,h,t,y0),index)
                if t==FINAL_THRESHOLD:visible=v
            if wrong is not None:
                fh,fw=fixture_template.shape
                wrong_score=cv2.matchTemplate(g,fixture_template,cv2.TM_CCOEFF_NORMED)
                wrong.update(nms(peak_candidates(wrong_score,FINAL_THRESHOLD),
                                 fw,fh,FINAL_THRESHOLD,y0),index)
            for k,box,s,counted in visible:
                x,y,bw,bh=box
                col=(50,210,50) if counted else (0,220,255)
                cv2.rectangle(frame,(x,y),(x+bw-1,y+bh-1),col,2)
                cv2.circle(frame,(x+bw//2,y+bh//2),3,col,-1)
                label(frame,f"ID {k}: {s:.2f}",(x,max(y-5,12)),col)
            cv2.line(frame,(LINE_X,0),(LINE_X,height-1),(40,80,255),2)
            cv2.rectangle(frame,(12,12),(318,83),(25,25,25),-1)
            count=len(trackers[FINAL_THRESHOLD].events)
            label(frame,f"SAYAC: {count}",(23,40),(255,255,255),.9)
            label(frame,f"x=480 | esik={FINAL_THRESHOLD:.2f} | kare={index}",
                  (23,67),(240,240,240),.50)
            writer.write(frame)
            if index in (350,599):
                save_image(out/f"konveyor_{name}_kare_{index}.png",frame)
            index+=1
    finally:
        cap.release();writer.release()
    gt=read_json(data/f"konveyor_{name}_dogru_cevap.json")
    assert index==gt["kare_sayisi"]
    results={str(t):evaluate_events(tr.events,gt) for t,tr in trackers.items()}
    if wrong is not None:results["wrong_template"]=evaluate_events(wrong.events,gt)
    rows=[dict(threshold=t,**{k:v for k,v in r.items() if k!="events"})
          for t,r in results.items()]
    write_csv(out/f"konveyor_{name}_esik.csv",rows)
    write_json(out/f"konveyor_{name}_olcum.json",results)
    return dict(frames=index,fps=fps,results=results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("veri"))
    parser.add_argument("--out",type=Path,default=Path("sonuclar"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    # Gri resmin tum islemlerde ayni sekilde uretilmesi.
    part=cv2.cvtColor(read_image(args.data/"sablon_parca.png"),cv2.COLOR_BGR2GRAY)
    belt=cv2.cvtColor(read_image(args.data/"sablon_konveyor.png"),cv2.COLOR_BGR2GRAY)
    result={"opencv":cv2.__version__,"numpy":np.__version__,
            "single":single_part(args.data,args.out,part)}
    print("Madde 1 tamam.",flush=True)
    result["fixtures"]={n:fixture(args.data,args.out,part,n) for n in "AB"}
    print("Madde 2 tamam.",flush=True)
    result["own"]=own_methods(args.data,args.out,part)
    print("Madde 3 tamam.",flush=True)
    result["videos"]={}
    result["videos"]["kolay"]=video_experiment(args.data,args.out,"kolay",belt)
    print("Kolay video tamam.",flush=True)
    result["videos"]["zor"]=video_experiment(args.data,args.out,"zor",belt,part)
    write_json(args.out/"tum_sonuclar.json",result)
    print("Tum deneyler tamam.",flush=True)


if __name__=="__main__":
    main()
