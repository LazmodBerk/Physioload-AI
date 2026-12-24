"""Engineering-design demonstration, single image only.
Run from repo root: python -m streamlit run demo/app.py
Smoke checks: python demo/app.py --self-test
"""
from __future__ import annotations
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from threading import Lock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from physioload.pose import MediaPipePoseEstimator
from demo.measurement_core import (ANGLES, LABELS, UNITS, DEFS, Decision, evaluate, analyze, PILOT_ID, TRUNK)

snapshot=json.loads((Path(__file__).with_name("pilot_thresholds.json")).read_text(encoding="utf-8"))
assert snapshot["experiment"]==PILOT_ID and snapshot["confirmed_on_development"] is False
THRESHOLDS=snapshot["thresholds"]
STATUS={"ACCEPTED":"KABUL","REJECTED":"RET","NOT_COMPUTABLE":"HESAPLANAMAZ"}
REASONS={
    "missing_required_landmark":"Gerekli nokta eksik veya görüntü dışında.",
    "degenerate_segment":"Segment çok kısa veya çakışık.",
    "unstable_perturbed_geometry":"Bozunumda geometri kararsız.",
    "invalid_measurement_geometry":"Geometrik hesap geçersiz.",
    "model_risk_unavailable":"Zorunlu risk girdisi yok.",
    "invalid_frozen_threshold":"Uygun pilot eşik yok.",
    "risk_above_frozen_threshold":"Risk pilot eşiğini aşıyor.",
    "required_inputs_present_and_risk_within_threshold":"Risk pilot eşik içinde.",
    "bilateral_independent_review_missing":"Bağımsız RGB çift taraf/düzlem incelemesi yok.",
    "verified_external_load_missing":"Doğrulanmış yük, kuvvet hattı ve metrik ölçek yok.",
    "no_pose":"Kişi algılanamadı.",
}
def overlay(image,common,observed,decisions):
    from PIL import ImageDraw,ImageFont
    img=image.copy();draw=ImageDraw.Draw(img)
    idx={n:i for i,n in enumerate(common.names)}
    links={("left_shoulder","right_shoulder"),("left_hip","right_hip"),
           ("left_shoulder","left_hip"),("right_shoulder","right_hip")}
    for _,triple in ANGLES.values(): links.update(zip(triple[:-1],triple[1:]))
    w=max(2,round(image.width/280))
    def point(n): return tuple(int(round(v)) for v in common.xy[idx[n]])
    def label(p,text):
        x,y=p
        try: font=ImageFont.truetype("DejaVuSans.ttf",max(12,int(image.width/65)))
        except OSError: font=ImageFont.load_default()
        b=draw.textbbox((0,0),text,font=font)
        x=max(0,min(image.width-(b[2]-b[0])-12,x+8))
        y=max(0,min(image.height-(b[3]-b[1])-12,y-8))
        draw.rectangle((x,y,x+b[2]-b[0]+10,y+b[3]-b[1]+10),fill="#202722")
        draw.text((x+5,y+4-b[1]),text,font=font,fill="white")
    for a,b in sorted(links):
        if observed[idx[a]] and observed[idx[b]]: draw.line([point(a),point(b)],fill="#32765e",width=w)
    for n in {k for _,t in ANGLES.values() for k in t}:
        if observed[idx[n]]:
            x,y=point(n);rr=max(3,w+1)
            draw.ellipse((x-rr,y-rr,x+rr,y+rr),fill="white",outline="#285846",width=w)
    by={d.name:d for d in decisions}
    for k,(_,t) in ANGLES.items():
        d=by[k]
        if d.status=="ACCEPTED": label(point(t[1]),f"{d.reported_value:.1f}°")
    d=by["trunk_orientation"]
    if d.status=="ACCEPTED":
        top=tuple(np.mean([point(TRUNK[0]),point(TRUNK[1])],axis=0))
        bottom=tuple(np.mean([point(TRUNK[2]),point(TRUNK[3])],axis=0))
        draw.line([bottom,top],fill="#b37c28",width=w)
    x,y=by["com_projection_x"],by["com_projection_y"]
    if x.status==y.status=="ACCEPTED":
        px,py=int(round(x.reported_value)),int(round(y.reported_value));rr=max(5,w*2)
        draw.ellipse((px-rr,py-rr,px+rr,py+rr),fill="#bd852d",outline="white",width=w)
        label((px,py),"2B merkez")
    return img

POSTURE_LABELS={"standing":"Ayakta duruş","arms_raised":"Kollar yukarıda",
    "trunk_flexion":"Gövde öne eğik","seated_or_squat":"Oturma / çömelme benzeri duruş",
    "lunge_like":"Hamle benzeri duruş","unknown":"Belirlenemedi"}

def live_posture_geometry(points):
    """Notebook proposal first, then exploratory partial-landmark live rules."""
    from physioload.design_extended import pose_proposal, angle
    def joint(side,names):
        try:
            a,b,c=(points[side+"_"+n] for n in names)
            return angle(a-b,c-b)
        except (KeyError,ValueError):
            return None
    sides=("left","right")
    knees=[joint(s,("hip","knee","ankle")) for s in sides]
    hips=[joint(s,("shoulder","hip","knee")) for s in sides]
    arms=[joint(s,("hip","shoulder","wrist")) for s in sides]
    torso=[points[s+"_shoulder"]-points[s+"_hip"] for s in sides
           if s+"_shoulder" in points and s+"_hip" in points]
    up=np.zeros(len(next(iter(points.values())))) if points else np.zeros(3)
    up[1]=-1.
    tilt=None
    if torso:
        try: tilt=angle(np.mean(torso,axis=0),up)
        except ValueError: pass
    def fmt(v): return "—" if v is None else f"{v:.1f}°"
    detail=f"Sol diz {fmt(knees[0])} · Sağ diz {fmt(knees[1])} · Sol kalça {fmt(hips[0])} · Sağ kalça {fmt(hips[1])} · Gövde/kamera düşeyi {fmt(tilt)}"
    k=[v for v in knees if v is not None]
    h=[v for v in hips if v is not None]
    arm=[v for v in arms if v is not None]
    if not k or not h or tilt is None:
        return "unknown",detail+" · Alt vücut veya gövde kanıtı eksik."
    label="unknown"
    if len(up)==3:
        try: label=pose_proposal(points,trial_id="",ground_up=up)
        except (KeyError,ValueError): pass
    if label=="unknown":
        if len(k)==2 and min(k)<=135 and max(k)>=150:
            label="lunge_like"
        elif max(k)<=150 and max(h)<=155:
            label="seated_or_squat"
        elif (len(up)==3 and len(k)==2 and len(h)==2 and min(k)>=145
              and max(h)<=155 and 30<=tilt<=150
              and all(np.dot(points[side+"_hip"]-points[side+"_knee"],up)>0
                      and np.dot(points[side+"_knee"]-points[side+"_ankle"],up)>0
                      for side in sides)):
            label="trunk_flexion"
        elif min(k)>=145 and max(h)<=155 and 30<=tilt<85:
            label="trunk_flexion"
        elif min(k)>=145 and min(h)>=140 and tilt<=35:
            if len(arm)==2 and min(arm)>=115:
                label="arms_raised"
            elif arm and max(arm)<=80:
                label="standing"
            else:
                label="standing"
    return label,detail

def classify_posture(pose):
    if pose is None:
        return "unknown","Kişi algılanamadı."
    required=[side+"_"+joint for side in ("left","right")
              for joint in ("shoulder","hip","knee","ankle","wrist")]
    idx={name:i for i,name in enumerate(pose.names)}
    attempts=[]
    for source,coords in (("3B",getattr(pose,"keypoints_world",None)),
                          ("2B",getattr(pose,"keypoints_xy",None))):
        if coords is None: continue
        points={}
        for name in required:
            if name not in idx: continue
            i=idx[name]
            p=np.asarray(coords[i],float)
            scores=[pose.confidence[i]]
            if pose.visibility is not None: scores.append(pose.visibility[i])
            scores=[v for v in scores if np.isfinite(v)]
            if p.shape==((3,) if source=="3B" else (2,)) and np.isfinite(p).all() and scores and min(scores)>=.35:
                points[name]=p
        label,detail=live_posture_geometry(points)
        detail=f"{source} · {len(points)}/{len(required)} uygun nokta · "+detail
        if label!="unknown": return label,detail
        attempts.append(detail)
    return "unknown"," | ".join(attempts) or "Model koordinatları mevcut değil."

def self_test():
    from demo.measurement_core import compute
    p={"left_shoulder":np.array([35.,20.]),"right_shoulder":np.array([65.,20.]),
       "left_elbow":np.array([35.,35.]),"right_elbow":np.array([65.,35.]),
       "left_wrist":np.array([20.,35.]),"right_wrist":np.array([80.,35.]),
       "left_hip":np.array([40.,50.]),"right_hip":np.array([60.,50.]),
       "left_knee":np.array([40.,70.]),"right_knee":np.array([60.,70.]),
       "left_ankle":np.array([40.,90.]),"right_ankle":np.array([60.,90.])}
    good={k:1. for k in p};bad={k:0. for k in p};diag=100.
    for k in DEFS:
        value,g=compute(k,p,diag);assert np.isfinite(value) and 0<=g<=1
    assert np.isclose(compute("left_elbow_angle",p,diag)[0],90)
    assert np.isclose(compute("trunk_orientation",p,diag)[0],-90)
    assert np.isclose(compute("com_projection_x",p,diag)[0],50)
    d=evaluate("left_elbow_angle",p,good,good,diag,THRESHOLDS)
    assert d.status=="ACCEPTED" and abs(d.reported_value-90)<1e-8 and d.components["B"] is None
    d=evaluate("left_elbow_angle",p,bad,bad,diag,THRESHOLDS)
    assert d.status=="REJECTED" and d.reported_value is None
    d=evaluate("left_elbow_angle",{},good,good,diag,THRESHOLDS)
    assert d.status=="NOT_COMPUTABLE" and d.reported_value is None
    d=evaluate("left_elbow_angle",p,good,{},diag,THRESHOLDS)
    assert d.profile=="C|G|U" and d.threshold==.5
    d=evaluate("knee_bilateral_asymmetry",p,good,good,diag,THRESHOLDS)
    assert d.reason=="bilateral_independent_review_missing"
    d=evaluate("knee_bilateral_asymmetry",p,good,good,diag,THRESHOLDS,bilateral_verified=True)
    assert d.status=="ACCEPTED" and abs(d.reported_value)<1e-8
    q={**p,"left_wrist":p["left_elbow"].copy()}
    assert evaluate("left_elbow_angle",q,good,good,diag,THRESHOLDS).reason=="degenerate_segment"
    q={**p,"left_wrist":p["left_elbow"]+np.array([.3,0.])}
    assert evaluate("left_elbow_angle",q,good,good,diag,THRESHOLDS).reason=="unstable_perturbed_geometry"
    assert classify_posture(None)[0]=="unknown"
    upright={}
    for side,x in (("left",-.2),("right",.2)):
        for joint,y in (("shoulder",-1.),("hip",0.),("knee",.5),("ankle",1.),("wrist",-.3)):
            upright[side+"_"+joint]=np.array([x,y,0.])
    assert live_posture_geometry(upright)[0]=="standing"
    raised={**upright,**{s+"_wrist":upright[s+"_shoulder"]+np.array([0.,-.5,0.]) for s in ("left","right")}}
    assert live_posture_geometry(raised)[0]=="arms_raised"
    seated={**upright}
    for side in ("left","right"):
        seated[side+"_knee"]=upright[side+"_hip"]+np.array([0.,0.,.5])
        seated[side+"_ankle"]=seated[side+"_knee"]+np.array([0.,.5,0.])
    assert live_posture_geometry(seated)[0]=="seated_or_squat"
    partial={k:v for k,v in upright.items() if not k.endswith("wrist") and not k.startswith("right_")}
    assert live_posture_geometry(partial)[0]=="standing"
    assert live_posture_geometry({k:v[:2] for k,v in upright.items()})[0]=="standing"
    assert live_posture_geometry({})[0]=="unknown"
    print("PASS: nine geometric definitions, demo decision and posture checks")

def main():
    import streamlit as st
    import pandas as pd
    from PIL import Image,ImageOps,UnidentifiedImageError
    st.set_page_config(page_title="PhysioLoad AI | Tasarım",layout="wide")
    st.title("PhysioLoad AI")
    st.caption("MÜHENDİSLİK TASARIMI  /  Tek RGB kare • MediaPipe Heavy • 2B geometrik ölçümler")
    st.markdown("Görüntüyü yakala, ölçümleri ve Kalite Kapısı gerekçelerini incele.")
    st.caption("Ön doğrulama prototipi. Anatomik 3B açı, gerçek yük/CoP veya klinik yorum değildir.")
    @st.cache_resource
    def model(): return MediaPipePoseEstimator(),Lock()
    with st.sidebar:
        st.header("Tasarım kapsamı")
        st.write("9 geometrik gösterge · 3 koşullu mekanik gösterge · pilot risk")
        st.caption("B bağımsız kamera/düzlem bilgisi yok; kullanılmıyor. Eşikler nihai onaylı değildir.")
        st.caption(f"Pilot: {snapshot['experiment']} | kaynak: {snapshot['source_commit']}")
        st.caption("Asimetri ve antropometrik X/Y için sabit pilot eşikler; bağımsız test yok.")
        if st.button("Modeli hazırla"):
            try:
                with st.spinner("Model hazırlanıyor..."): model()
                st.success("Model hazır.")
            except Exception as exc: st.error("Model yüklenemedi: "+str(exc))
        st.caption("İlk ağırlık indirmesi internet gerektirebilir. Kareler diske yazılmaz.")
    mode=st.radio("Görüntü kaynağı",["Kamera","Tek fotoğraf (yedek)"],horizontal=True)
    if mode!="Kamera":
        captured=st.file_uploader("JPG / PNG",type=["jpg","jpeg","png"])
    left,right=st.columns([1,1])
    left.caption("Orijinal görüntü")
    right.caption("İşlenmiş görüntü")
    if mode=="Kamera":
        captured=left.camera_input("Kare yakala",label_visibility="collapsed")
    if captured is None:
        st.session_state.pop("demo_pose",None)
        with right: st.write("Kare yakalandığında sonuç burada görünür.")
        return
    raw=captured.getvalue();digest=sha256(raw).hexdigest()
    cached=st.session_state.get("demo_pose")
    if cached is None or cached[0]!=digest:
        try:
            with Image.open(BytesIO(raw)) as im:
                if im.width*im.height>24_000_000: raise ValueError("Görüntü 24 megapikselden büyük.")
                image=ImageOps.exif_transpose(im).convert("RGB")
            estimator,lock=model()
            with st.spinner("Kare analiz ediliyor..."):
                try:
                    with lock: pose=estimator.predict(np.asarray(image))
                except RuntimeError as exc:
                    if "did not detect a pose" not in str(exc): raise
                    pose=None
            cached=(digest,image,pose);st.session_state["demo_pose"]=cached
        except Exception as exc:
            st.session_state.pop("demo_pose",None)
            st.error("Analiz tamamlanamadı: "+str(exc));return
    _,image,pose=cached
    if mode!="Kamera":
        left.image(image,use_container_width=True)
    with left:
        with st.expander("İsteğe bağlı bağımsız RGB incelemesi"):
            st.caption("Asimetri yalnız bu karede iki diz zinciri aynı karşılaştırılabilir görüntü düzlemindeyse ve operatör bunu RGB üzerinden ayrı incelemişse hesaplanır. Bu onay B açısını doğrulamaz.")
            review=st.checkbox("Bu karede iki zincirin görünür ve karşılaştırılabilir olduğunu bağımsız RGB incelemesiyle doğruladım.",key="review_"+digest)
            evidence=st.text_input("İnceleme gerekçesi (zorunlu)",key="evidence_"+digest) if review else ""
    if pose is None:
        decisions=[Decision(k,"NOT_COMPUTABLE","no_pose") for k in LABELS]
        annotated=image
    else:
        decisions,common,observed=analyze(pose,image.width,image.height,THRESHOLDS,bilateral_verified=bool(review and evidence.strip()))
        annotated=overlay(image,common,observed,decisions)
    with right:
        st.image(annotated,caption="2B iskelet · yalnız kabul edilen açılar etiketlenir",use_container_width=True)
        if pose is not None: st.caption(f"Model çıkarımı: {pose.inference_ms:.0f} ms (arayüz ve risk hesabı hariç)")
    st.divider()
    st.subheader("Duruş önerisi (deneysel, doğrulanmadı)")
    posture,detail=classify_posture(pose)
    st.metric("Tahmini duruş (3B / 2B)",POSTURE_LABELS[posture])
    st.caption(detail)
    st.caption("Notebook geometrik kuralları ve canlı görüntüye uyarlanmış deneysel eşikler kullanılır. 3B öncelikli, 2B yedektir; kısmi görünürlükte tahmin daha belirsizdir. CSV gerekmez. Kamera düşeyi gerçek yerçekimi yönü olarak kalibre edilmemiştir; eğik kamera sonucu etkileyebilir. Oturma/çömelme ayrımı tek karede kesin değildir. Bu deneysel çıktı doğrulanmış sınıflandırıcı veya B riski değildir.")
    st.subheader("Ölçüm bazlı sonuçlar")
    summary=st.columns(3)
    for col,status in zip(summary,STATUS):
        col.metric(STATUS[status],sum(d.status==status for d in decisions))
    def show(ds):
        st.dataframe(pd.DataFrame([{"Gösterge":LABELS[d.name],"Değer":f"{d.reported_value:.2f}{UNITS[d.name]}" if d.reported_value is not None else "—",
            "Risk":f"{d.risk:.4f}" if d.risk is not None else "—","Pilot eşik":f"{d.threshold:.4f}" if d.threshold is not None else "—",
            "Karar":STATUS[d.status],"Gerekçe":REASONS.get(d.reason,d.reason)} for d in ds]),hide_index=True,use_container_width=True)
    tabs=st.tabs(["Eklem açıları","Postür geometrisi","Koşullu mekanik"])
    with tabs[0]: show([d for d in decisions if d.name in ANGLES])
    with tabs[1]:
        show([d for d in decisions if d.name in DEFS and d.name not in ANGLES])
        st.caption("Antropometrik X/Y, basitleştirilmiş 2B piksel konumudur; CoP, gerçek 3B CoM veya kuvvet paylaşımı değildir.")
    with tabs[2]: show([d for d in decisions if d.name not in DEFS])
    st.subheader("Kalite Kapısı — ölçüm ayrıntısı")
    by={d.name:d for d in decisions}
    name=st.selectbox("Gösterge seç",list(DEFS),format_func=LABELS.get)
    d=by[name]
    labels={"C":"Model güveni","V":"Görünürlük","B":"Kamera/düzlem","G":"Geometrik koşullanma","U":"Duyarlılık"}
    st.dataframe(pd.DataFrame([{"Bileşen":k+" — "+v,"Risk":f"{d.components[k]:.4f}" if d.components.get(k) is not None else "Mevcut değil"} for k,v in labels.items()]),hide_index=True,use_container_width=True)
    st.write("Profil: "+(d.profile or "—")+"  |  Eşik kaynağı: "+(d.origin or "—")+"  |  Karar: "+STATUS[d.status])
    st.caption("B sıfırla doldurulmaz ve bu pilot karara katılmaz. Önceki v1/06a ön deneyinde eşit ağırlıklı tahmini B, %50 kapsamda ortak 412 ölçüm havuzunun MAE değerini 4,703° → 6,487° artırmıştır. Bu bulgu ön/arka pilotla sınırlıdır; canlı kare doğruluğu değildir. B geliştirme ve nihai kalibrasyon bitirme kapsamıdır.")

if __name__=="__main__":
    if "--self-test" in sys.argv: self_test()
    else: main()
