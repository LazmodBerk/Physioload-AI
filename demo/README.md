# PhysioLoad AI — Mühendislik tasarımı demosu

Tek RGB kamera karesi (veya tek fotoğraf yedeği), MediaPipe Heavy ve dört
görüntü düzlemi açısı: sağ/sol diz ve dirsek. Kamera önizlemesi tarayıcıdadır;
çıkarım sadece yakalanan karede çalışır, video akışı analiz edilmez.
İskelet tahmini, A3 risk, pilot eşik ve gerekçeli KABUL/RET/HESAPLANAMAZ gösterilir.
RET/HESAPLANAMAZ için açı yayımlanmaz.

## Kurulum (depo kökünde, mevcut Python 3.10+ sanal ortamında)

```bash
python -m pip install -e .
python -m pip install -r demo/requirements.txt
python demo/app.py --self-test
python -m streamlit run demo/app.py --server.address 127.0.0.1
```

Tarayıcıda http://localhost:8501 adresini aç, kamera iznini ver, yan panelden
Modeli hazırla düğmesine bas ve sabit bir pozda kare yakala. İlk model ağırlığı
indirmesi internet gerektirebilir; prova öncesinde ağırlığı indir.
Kamera çalışmazsa tek fotoğraf yedeğini kullan. Ctrl+C ile kapat.
Görüntüler uygulama tarafından dosyaya kaydedilmez. Yalnız yerel kullanım.

## Deney kapsamı ve sınırlar

- Mevcut physioload.pose, landmarks, geometry, risk_profiles modüllerini kullanır.
- Notebook 04–07'deki dört açıya ilişkin geometri, üç bozunum seviyesi,
  risk sıralama bileşenleri ve karar mantığı uyarlanmıştır. Dört açı için
  validation_profile_thresholds.csv arşivindeki tam hassasiyetli C|V|G|U
  değerleri kullanılır; C|G|U için aynı arşivin fixed_pilot 0,50 eşiği.
- Kaynak: engineering_prevalidation_30682ec36a02a51f, 8b32461.
  Eşikler keşifsel olup danışman onaylı ana deney eşiği değildir.
- B yoktur; görüntü düzlemi bağımsız doğrulanmış sayılmaz. Canlı karede
  görüntü dışındaki kritik noktalar ayrıca eksik kabul edilir. Görüntü
  düzlemi açısı anatomik 3B açı değildir. Referans olmadığından canlı doğruluk
  yüzdesi veya gerçek hata ölçülmez. Dört açının hepsi reddedilebilir.
- Kamera sürekli analiz, yönelim/asimetri/antropometri, kuvvet/moment, CoP/GRF,
  çoklu model seçimi, A0–A3 karşılaştırma ekranı, rapor dışa aktarma, kayıt
  geçmişi, kullanıcı yönetimi, bağımsız test ve nihai kalibrasyon bu küçük
  demoda yoktur. Bitirme aşamasında kapsam ve kanıt genişletilecektir.

## Prova

1. Tam vücut görünürken sabit bir kare yakala.
2. Kollarını kaldırıp yeni bir kare yakala; dirsek açılarını incele.
3. Bir eklemi görüntü dışına çıkar. İlgili açının hesaplanamaz olmasını
   gözlemle; algılayıcı örtülü eklemi tahmin ederse karar risk puanına göre
   değişebilir. Belirli bir karar önceden garanti edilmez.

Self-test yedi sentetik geometri/karar senaryosunu kontrol eder. Gerçek kamera
ve model çıkarımı ayrıca yerel prova gerektirir; bağımsız doğruluk kanıtı değildir.
