"""Jupyter/Colab interactive review interface."""
import html
import ipywidgets as w
from IPython.display import display
from physioload.reference_review import POSES, VIEWS, ReviewSession


def show_review_panel(session: ReviewSession, suggestions=None, priority_keys=()):
    reference_mode = suggestions is not None
    suggestions = {} if suggestions is None else suggestions.set_index("key").to_dict("index")
    if reference_mode:
        from physioload.design_extended import reference_selection_metadata
    options = [("Belirsiz", "unknown"), ("Uygun / evet", "yes"), ("Uygun değil / hayır", "no")]
    layout = w.Layout(width="100%")
    image = w.Image(format="jpeg", layout=layout)
    heading = w.HTML()
    progress = w.HTML()
    feedback = w.HTML()
    reviewer = w.Text(description="İnceleyen", layout=layout)
    alignment = w.Dropdown(description="Hizalama", options=options, layout=layout)
    visibility = w.Dropdown(description="Görünürlük", options=options, layout=layout)
    pose = w.Dropdown(description="Duruş", options=[(v,k) for k,v in POSES.items()], layout=layout)
    view = w.Dropdown(description="Görünüm", options=[(v,k) for k,v in VIEWS.items()], layout=layout)
    plane = w.Dropdown(description="2B düzlem", options=options, layout=layout)
    bilateral = w.Dropdown(description="Çift taraf", options=options, layout=layout)
    degree = w.Text(description="Sapma °", placeholder="Bilinmiyorsa boş bırak", layout=layout)
    basis = w.Textarea(description="Derece kanıtı", placeholder="Kalibrasyon veya gerekçeli ölçüm; sayı uydurma", layout=layout)
    reference_degree = w.Text(description="Referans yönü °", disabled=True, layout=layout,
                              style={"description_width": "140px"})
    reference_basis = w.Textarea(description="Referans kanıtı", disabled=True, layout=layout,
                                 style={"description_width": "140px"})
    reference_help = w.HTML(value="Bu açı 3B referanstan hesaplanan 0–180° gövde yönelimidir; "
                            "yalnız örneklem seçimi ve doğrulama içindir. B riski değildir. "
                            "Bağımsız RGB geometri incelemesi ayrı kalır.")
    notes = w.Textarea(description="Gözlem", placeholder="Bu karede hizalama, görünürlük, duruş ve düzlem gerekçesi", layout=layout)
    index = w.BoundedIntText(value=1, min=1, max=len(session.rows), description="Kare")
    prev = w.Button(description="Önceki")
    next_ = w.Button(description="Sonraki")
    pending = w.Button(description="İlk incelenmemiş")
    save = w.Button(description="Kaydet ve ilerle", button_style="success")
    export = w.Button(description="JSON haritalarını üret", button_style="info")
    state = {"key": None}
    priority_keys = set(priority_keys)

    def message(value, error=False):
        feedback.value = '<span style="color:'+("#b91c1c" if error else "#15803d")+'">'+html.escape(str(value))+'</span>'

    def refresh():
        s = session.summary()
        progress.value = ("<b>İncelenen: {reviewed}/{queue} · Uygun aday: {eligible_review} · "
                          "Kişi: {subjects} · Duruş: {poses} · Görünüm: {views} · "
                          "Derecesi gerekçeli: {with_view_deviation}</b><br>"
                          "Bu sayılar inceleme adaylarıdır; nihai kapsam son seçim hücresinde hesaplanır.").format(**s)

    def load(*_):
        row = session.rows.iloc[index.value-1]
        key = row.key
        state["key"] = None
        save.disabled = True
        try:
            _, _, content, _ = session.evidence(key)
            image.value = content
            state["key"] = key
            save.disabled = False
            current = session.records.get(key, {})
            heading.value = "<b>"+html.escape(f"{index.value}/{len(session.rows)} | {row.dataset} | {row.subject_id} | {row.trial_id} | {row.camera_id} | kare {row.sample_frame}")+"</b><br>Sol: RGB · Sağ: referans eklem izdüşümü"
            if current.get("reviewer"):
                reviewer.value = current["reviewer"]
            for field, widget in (("alignment",alignment),("visibility",visibility),("pose",pose),
                                  ("view",view),("plane",plane),("bilateral",bilateral)):
                suggestion = suggestions.get(key, {})
                default = suggestion.get("auto_"+field,"unknown") if field in {"pose","view"} else "unknown"
                widget.value = current.get(field,default)
            suggestion = suggestions.get(key,{})
            if reference_mode:
                metadata = reference_selection_metadata(suggestion)
                reference_degree.value = (f"{metadata['reference_torso_bearing_deg']:.2f}"
                                          if metadata else "")
                reference_basis.value = (
                    "Otomatik: kalibre edilmiş kamera koordinatlarında 3B omuz ve kalça noktaları, "
                    "gövde ön yönü ile gövdeye doğru kamera görüş doğrultusu. "
                    + metadata["reference_view_basis"]
                    if metadata else "Geçerli referans yönü hesaplanamadı; boş bırakıldı.")
                if metadata:
                    heading.value += "<br>Referans önerisi (onay değil): " + html.escape(
                        f"{VIEWS.get(metadata['reference_view_label'], 'Belirsiz')} | "
                        f"{metadata['reference_torso_bearing_deg']:.2f}°"
                        + (" | sınıra yakın, kontrol et" if metadata["reference_view_boundary_review"] else ""))
            degree.value = "" if current.get("deviation_deg") is None else str(current["deviation_deg"])
            basis.value = current.get("deviation_basis","")
            notes.value = current.get("notes","")
            if reference_mode and suggestion.get("screen_notes"):
                heading.value += "<br>Otomatik ön eleme: " + html.escape(str(suggestion["screen_notes"]))
                heading.value += "<br>Çift taraf RGB önerisi: " + html.escape(str(suggestion.get("screen_bilateral","unknown")))
                if not current:
                    for field, widget in (("alignment", alignment), ("visibility", visibility), ("plane", plane)):
                        proposed = suggestion.get("screen_"+field)
                        if proposed in {"yes","no","unknown"}:
                            widget.value = proposed
                    notes.value = "Otomatik öneri: " + str(suggestion["screen_notes"]) + "\nİnsan gözlemi: "
            message("Kayıtlı karar; değiştirebilirsin." if current else "Henüz incelenmedi.")
        except Exception as exc:
            image.value = b""
            reference_degree.value = ""
            reference_basis.value = ""
            message(exc, True)
        refresh()

    def first_pending(_=None):
        for i,key in enumerate(session.rows.key,1):
            if key not in session.records and (not priority_keys or key in priority_keys):
                if index.value == i:
                    load()
                else:
                    index.value = i
                return
        message("Öncelikli denetim kareleri incelendi. Son hücreyi çalıştırabilirsin.")

    def save_review(_):
        if state["key"] is None:
            return
        try:
            key = state["key"]
            if reference_mode and notes.value.startswith("Otomatik öneri:") and not notes.value.rsplit("İnsan gözlemi:",1)[-1].strip():
                raise ValueError("Denetimde kısa gerçek insan gözlemi ekleyin.")
            session.save(key, reviewer=reviewer.value, alignment=alignment.value,
                         pose=pose.value, view=view.value, visibility=visibility.value,
                         plane=plane.value, bilateral=bilateral.value, notes=notes.value,
                         deviation=degree.value, deviation_basis=basis.value,
                         reference_suggestion=suggestions.get(key, {}) if reference_mode else None)
            refresh()
            if priority_keys:
                first_pending()
            elif index.value < index.max:
                index.value += 1
                message("Önceki karar Drive'a kaydedildi.")
            else:
                message("Karar Drive'a kaydedildi. İlk incelenmemiş düğmesiyle kontrol et.")
        except Exception as exc:
            message(exc, True)

    def export_maps(_):
        try:
            session.export()
            message("İki reviewed JSON haritası kaydedildi. Son hücreyle ön doğrulamayı oluştur.")
        except Exception as exc:
            message(exc, True)

    index.observe(load, names="value")
    prev.on_click(lambda _: setattr(index,"value",max(index.min,index.value-1)))
    next_.on_click(lambda _: setattr(index,"value",min(index.max,index.value+1)))
    pending.on_click(first_pending)
    save.on_click(save_review)
    export.on_click(export_maps)
    angle_fields = ([reference_degree, reference_basis, reference_help] if reference_mode else [degree, basis])
    display(w.VBox([progress, heading, w.HBox([prev,index,next_]),pending,image,reviewer,
                    alignment,visibility,pose,view,plane,bilateral,*angle_fields,notes,
                    save,export,feedback], layout=layout))
    first_pending()
    if state["key"] is None:
        load()
