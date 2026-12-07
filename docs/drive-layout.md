# Google Drive yerleşimi

# Tasarım dönemi ve v1 veri sözleşmesi

Fit3D ve MPI-INF-3DHP aktif, Human3.6M erişimi bekleniyor; OpenCap yalnız yöntemsel kaynak. Ham sürüm v2. Kişi bölümü 8/4/4. Teknik ön deneme 30/5/3; bu dönemki bilimsel pilot 150 doğrulanmış RGB–referans görüntüsü, 5 kişi, 3 semantik duruş, 2 görünüm ve 3 ortak referanslı eklem göstergesi. 1000/10 ana deney ikinci döneme aittir.

Kalıcı kök PhysioLoad_AI_Project/data/v1. Alt klasörler metadata, interim, processed, splits, reference_review, models/{checkpoints,calibrators}, outputs/{predictions,metrics,figures,reports,logs}. 03–08 aynı giriş içerik özetiyle engineering_prevalidation_<id> veya main_<id> altına yazılır. Eski dosyalar silinmez. Daha önce kategori/v1 düzenine geçilmişse scripts/migrate_v1_layout.py önce kuru çalışma, sonra --apply; farklı hedef içerikleri elle çözülmeden üzerine yazılmaz.


Ayrıntılar: [araştırma uyumu](research-audit.md).
