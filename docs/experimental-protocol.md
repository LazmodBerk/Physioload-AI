# Deney Protokolü

## Ana araştırma sorusu

Tek RGB görüntüsünde landmark konum hatalarının farklı statik biyomekanik
ölçümlere etkisi, ölçüm bazlı seçici güvenilirlik kararlarını iyileştirebilir mi?

## Deney sırası

1. Fit3D ve MPI-INF-3DHP erişim, lisans, kamera ve referans uygunluğunu doğrula.
   Human3.6M erişim izni alınana kadar deney kapsamı dışındadır ve hiçbir
   sonuçta kullanılmış gibi gösterilmez.
   Doğrulanmış görünüm ve semantik duruş etiketleri için gerçek inceleme
   kanıtı gerekir; eksik etiketler unknown kalır. MPI sayısal izdüşüm uyumu
   tek başına RGB zaman/anatomi eşleşmesi değildir. Fit3D örtüşme onayı gerekir.
2. MediaPipe ile RTMPose modellerini aynı görüntüler ve ortak landmark şemasıyla
   karşılaştır.
3. Referans 3B noktaları ilgili kamera düzlemine izdüşürerek eşdeğer 2B
   referans ölçümler oluştur.
4. Seçilen landmarklara gerekçelendirilmiş büyüklük ve yönlerde kontrollü
   bozunum uygula.
5. Her ölçüm için Ölçüm Duyarlılık Profili ve Hata Etki Haritası üret.
6. Fiziksel geçerlilik ön denetimini uygula.
7. A0–A4 aşamalarını aynı veri ayrımlarında değerlendir.

Statik görüntü hazırlamada çalışma süresini sınırlamak için her veri seti ve
split içinde kişiler round-robin dolaşılarak sabit seed ile en fazla 150 medya
işi seçilir. Her video veya görüntü dizisinden, önceden tanımlı düşük-hareket
koşullarını geçen aralıklardan en fazla 16 temsilci alınır. Bu sınırlar test
sonucuna bakarak değiştirilmez; kullanılan değerler nihai raporun köken
bilgisine yazılır.
Asgari 5 kişi, 30 doğrulanmış görüntü ve 3 tanımlı duruş geliştirme kapsamıdır.
02 yalnız geliştirme verisinde 27 eşik alternatifini inceler ve testten önce
protokolü kilitler. Kapsam tek başına bilimsel onay değildir.

## Birincil ölçütler

- Landmark konumu: karşılaştırılabilir koordinatlarda konum hatası ve PCK
- Eklem açısı: derece cinsinden MAE ve RMSE
- Ağır hata ayrımı: AUROC ve AUPRC
- Seçici tahmin: kabul oranı, kabul edilen ölçümlerin hatası ve AURC
- Açıklanabilirlik: doğru durum ve gerekçe kodu oranı
- Hata Etki Haritası: en etkili landmark sıralamasının bozunum deneyleriyle
  tutarlılığı

## Veri ayrımı ve eşik seçimi

Kişi ve deneme bazında train, validation ve test ayrımı kullanılır. Aynı kişinin
farklı kamera veya denemeleri farklı bölümlere geçemez. Kalite Kapısı eşikleri
yalnız validation bölümünde seçilir. Test bölümü nihai değerlendirmeye ayrılır.
Her aktif veri setindeki sekiz kişi sabit seed ile 4 train, 2 validation ve
2 test olarak ayrılır; iki veri seti birlikte 8/4/4 kişi dağılımı oluşturur.

## A0–A4 karşılaştırmaları

1. A0 kritik landmark güveni C
2. A1 + bağımsız görünürlük V
3. A2 + kamera/düzlem B ve geometri G
4. A3 + tahmin duyarlılığı U
5. A4 fiziksel geçerlilik ve üç durumlu karar

Zamansal medyan ana A0–A4 karşılaştırmasına dahil olmayan yardımcı deneydir.

A0–A3 aynı doğrulanmış, hesaplanabilir referans havuzunda eşit kabul sayısıyla karşılaştırılır. A4 tüm adaylarda ayrı raporlanır. Gerçek deney
sonuçları oluşmadan yeni mimarinin daha iyi olduğu varsayılmaz. Sayısal eşikler
literatür, veri uygunluğu, validasyon dağılımı ve danışman kararıyla
gerekçelendirilir.

