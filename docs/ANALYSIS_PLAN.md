# Analiz Planı (ön kayıt) — v1.0 (DONDURULDU: 8 Kasım 2026, `git tag analysis-plan-v1`)

> **Durum:** Donduruldu. Pilot özeti §11.5'te; yürütme §13'te. v0.9 içeriği 7 Kasım'da onaylandı; v0.10 değişiklikleri (K45–K51) sapma kaydında.
> Bu etiketten sonra yapılan her değişiklik §12'deki sapma kaydına gerekçesiyle yazılır ve makalede raporlanır.
> **Kural:** Test günlerinin (2017 Tue–Fri; 2018 Fold 1'de Thu, Fold 2'de Fri) metrikleri plan donmadan **hesaplanmaz ve görülmez.**
> Karar numaraları (K…) proje durum dosyasındaki karar günlüğüne atıftır.

---

## 1. Amaç, araştırma soruları ve hipotezler

**Amaç:** Görünüm (Zeek / NFStream), bağlam (akış / host penceresi) ve dedektör seçiminin, saldırıların **ne kadar erken**
(TTD) ve **sabit bir alarm bütçesinde ne kadar az yanlış alarmla** yakalandığına etkisini, düzeltilmiş etiketlerle ve iki ağda ölçmek.

| AS | Soru | Hipotez (yönlü) | Birincil karşılaştırma |
|---|---|---|---|
| AS1 | Görünüm TTD ve FA/saat'i etkiler mi? | H1: Zeek görünümü NFStream'e göre daha kısa TTD verir (protokol semantiği + daha kısa dışa verme gecikmesi, K35). | Aynı bağlam × dedektörde Zeek vs NFStream |
| AS2 | Host bağlamı tespiti hızlandırır mı? LSTM ek katkı sağlar mı? | H2a: Pencere (W=300) akış düzeyine göre derin katman epizodlarında (C2, iç keşif) daha yüksek tespit oranı ve kısa TTD verir. H2b: LSTM-AE, aynı penceredeki Dense AE'ye göre ek kazanç sağlamaz ya da küçük sağlar (sıfır hipotezine yakın beklenti). | Aynı görünüm × dedektörde pencere vs akış; LSTM-AE vs Dense AE (pencere) |
| AS3 | Etiket düzeltmesi değerlendirmeyi değiştirir mi? (sadece 2017, K18) | H3: Orijinal CIC etiketleriyle hesaplanan yanlış alarm oranı ve recall, düzeltilmiş etiketlere göre sistematik olarak farklıdır; özellikle Infiltration iç taraması orijinal etikette yanlış alarm sayılır. | Aynı skorlar, iki etiket seti |
| AS4 | Performans–maliyet dengesi nedir? | (Betimsel) | Eğitim süresi, çıkarım hızı, tepe RAM |
| AS5 | Kararları hangi öznitelikler yönlendirir, açıklamalar kararlı mı? | (Betimsel; F7) | SHAP sıralama korelasyonları |

---

## 2. Veri, birimler ve dahil etme kuralları

- **Veri setleri:** CIC-IDS-2017 (Mon–Fri), CSE-CIC-IDS2018 (Wed 28-02, Thu 01-03, Fri 02-03). Ham PCAP → Zeek 9.0.0 ve NFStream 6.6.0 (K3, K28, K30, K31).
- **Etiketler:** CNS2022 düzeltilmiş etiketleri (K19) aktarımla (K20r) + kural tabanlı son sınıflar (K33). 2017'de ek olarak orijinal CIC etiketleri (D faktörü, K18).
- **Sınıflar ve kullanım:**

| Sınıf | Eğitim | Değerlendirme |
|---|---|---|
| benign (aktarılan) | Evet (§4 dışlamalarıyla) | Negatif |
| benign `inferred` (K33 R2) | Evet | Negatif |
| attack (aktarılan) | Hayır | Pozitif |
| attack `inferred` (K33 R1) | Hayır | Pozitif (ana kol); duyarlılıkta "ignore" |
| attempted (K17r) | Hayır | Ignore (ana kol); duyarlılıkta benign / saldırı |
| background (R3), unmatched (R4), uncertain | Hayır | Ignore |
| excluded_file (R0) | Hayır | Hiç kullanılmaz |

- **Tekilleştirme (K29):** 2018'de `m_keep = False` olan akışlar hiçbir aşamada kullanılmaz.
- **Ara kayıtlar (K30, K35):** Zeek `conn_long` satırları (`m_kind = snapshot`) akış düzeyinde **ayrı skorlama örneği**dir (alarm anı = ara kayıt anı); etiketi ait olduğu bağlantınınkidir. Pencere özniteliklerine girmez (K37).
- **İç host'lar (K38):** 2017 `192.168.10.0/24`, 2018 `172.31.64.0/18`; IPv6 pencere düzeyine girmez.
- **Epizodlar (K32):** Δ = 900 sn; 2017'de 23, 2018'de 14 epizod. Epizod başlangıcı `t_0` = epizodun Attempted olmayan ilk saldırı akışının başlangıcı; bitiş = son saldırı akışının bitişi.
  Epizod host kümesi = özne + özneyle saldırı akışı olan iç karşı taraflar; her karşı taraf için **temas aralığı** = özneyle saldırı akışlarının ilk başlangıcı → son bitişi (K46). Test epizodları: 2017'de 23 (n_hosts çoğunlukla 1; Thu Infiltration 2 ve 12), 2018'de 11 (Thu Infiltration 23 host, 345 dk; Fri Bot 10 × 1 host); Wed'in 3 epizodu (14 ve 23 host) sadece LODO'da.
- **Isınma pencereleri:** `m_warmup` (host'un günün ilk 60 dk'sı) eğitimden çıkarılır; değerlendirmede tutulur.

---

## 3. Deney matrisi (K22)

**Ana matris (veri seti başına 14 yapılandırma, toplam 28):**

| Görünüm | Bağlam | Dedektörler |
|---|---|---|
| Zeek, NFStream | Akış | IF, ECOD, Dense AE |
| Zeek, NFStream | Pencere W = 300 sn (+ beacon öznitelikleri K24r) | IF, ECOD, Dense AE, LSTM-AE (L = 30) |

**Ablasyonlar (ana çıkarıma girmez, ayrı raporlanır):**

| Ablasyon | Düzeyler | Kapsam |
|---|---|---|
| Pencere uzunluğu | W ∈ {60, 300, 900} | IF, ECOD, Dense AE |
| LSTM sekans uzunluğu | L ∈ {10, 30, 50} | LSTM-AE, iki görünüm, iki veri seti |
| Beacon öznitelikleri | yok / naif / düzeltilmiş (K24r) | Pencere W=300, IF + Dense AE |
| Hedef port | dışarıda (ana) / kategorik öznitelik | Akış, IF + Dense AE |
| Dışa verme gecikmesi (K35) | açık (ana) / kapalı | Bütün ana yapılandırmalar, sadece TTD (AS1 tablosunda ana sonuçla yan yana) |

**Referans dedektör (K49):** `maxz` (ön işlenmiş vektörde max\|z\|) bütün ana yapılandırmalarda koşulur; hipotez testlerine girmez, "basit tek değişkenli sapma" taban çizgisi olarak raporlanır.

---

## 4. Bölmeler (eğitim / doğrulama / test)

**Eğitim/doğrulama ayrımı (K40, aralıklı bloklar):** Eğitim günü, eğitime uygun satırların zaman aralığında 30 dakikalık bloklara bölünür; her 5. blok doğrulama (eşik ayarı ve erken durdurma), diğerleri eğitim (~%80/%20). Doğrulama böylece günün her saatini temsil eder. Pencerelerde purge: doğrulama penceresinin kapsadığı aralık önceki eğitim bloğuna taşıyorsa atılır (kendi W'si kadar). Akışlarda purge yok. Beacon geçmişi (3600 sn) ve LSTM sekans geçmişi ((L−1)·60 + W sn) bloklar arasında örtüşebilir (ham trafik geçmişi; etiket sızıntısı değildir; test günleri ayrı olduğu için teste sızıntı yoktur). 30 dk bloklarla tam purge mümkün değildir (bütün val pencereleri silinir); etkisi doğrulamada eşiğin hafif iyimser olmasıdır ve testte gerçekleşen FA/saat ile ölçülür (sınırlılık). **LSTM eğitim sekansları (K47):** sekansın bütün pencereleri `train` bölmesinde olmalıdır (val, purged, excluded ve saldırı pencereleri eğitim sekansına girmez); sekanslar gün sınırını aşmaz.

**2017:** Eğitim/doğrulama = Monday (aralıklı bloklar); test = Tue–Fri.

**2018 (ileriye doğru zincirleme):**

| Kat | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Fold 1 | Wed benign (bloklar) | Wed benign (her 5. blok) | Thu |
| Fold 2 | Wed + Thu benign (bloklar) | Wed + Thu benign (her 5. blok) | Fri (Bot) |

Wed'in Infiltration epizodları ana analizde test edilmez; ikincil "bir gün dışarıda" (LODO: Thu+Fri → Wed) analizinde raporlanır.

**2018 eğitim/doğrulama dışlamaları (K23r):**
- Ele geçirilmiş host'lar o gün **bütünüyle** dışarıda: Wed `172.31.69.24`, Thu `172.31.69.13`, Fri Bot kurbanları (10 host).
- Saldırgan/C2 adresleriyle yapılan bütün akışlar: `18.219.211.138`, `13.58.225.34`.
- İç tarama hedefleri: saldırı pencereleri boyunca ± 60 dk güvenlik payıyla dışarıda (duyarlılık: 0 / 30 / 120 dk).
- 2017 Monday saldırısız olduğu için dışlama yok.


**Eğitim örneklem tavanı:** Akış düzeyinde eğitim kümesi en fazla 1.000.000 akışa, tohuma bağlı rastgele örneklemle indirilir (zaman sırası korunarak). Pencere düzeyinde tavan yok.

---

## 5. Ön işleme (K36, K39)

1. Sadece `f_`, `b_`, `w_` (sayısal) ve `c_` (kategorik) sütunlar; `m_` sütunları asla.
2. Eleme: Eğitim verisinde sabit ya da > %95 NaN olan sütunlar atılır. Protokol logu öznitelikleri için "kayıt var mı" ikili göstergesi eklenir.
3. Sayısal: negatif olmayan sütunlara `log1p`; eksik değerler eğitim medyanıyla doldurulur + eksiklik göstergesi; `RobustScaler` (sadece eğitime uyarlanır); ölçeklenmiş değerler [−10, 10] aralığına kırpılır.
4. Kategorik: Eğitimde en sık 20 değer + "diğer" → one-hot.
5. Bütün dönüşümler eğitim verisine uyarlanır, doğrulama ve teste aynen uygulanır; dönüşüm nesneleri koşu dizinine kaydedilir.

---

## 6. Dedektörler (hiperparametreler önceden sabit; testte ayar yok)

| Dedektör | Ayar | Skor |
|---|---|---|
| Isolation Forest (sklearn) | `n_estimators=300`, `max_samples=256`, `max_features=1.0` | `-score_samples` |
| ECOD (Li vd., 2023; kendi uygulaması, `src/yltez/detectors.py`) | parametresiz; ampirik CDF'ler **sadece eğitim verisinden** (endüktif) | max(sol kuyruk, sağ kuyruk, çarpıklığa göre otomatik) toplam −log olasılık (deterministik; tohum yok) |
| Dense AE (PyTorch) | gizli katmanlar [64, 32] → darboğaz 8 → [32, 64]; ReLU; MSE; Adam lr 1e-3, weight decay 1e-5; batch 512; doğrulama yeniden yapılandırma hatasında erken durdurma; **eğitim bütçesi gradyan adımıyla (K50):** epoch üst sınırı = max(50, ⌈5000 / adım_per_epoch⌉) ≤ 500, sabır = max(5, ⌈500 / adım_per_epoch⌉) (büyük veride 50 / 5) | Örnek başına ortalama kare hata |
| maxz (referans, K49) | parametresiz | max\|z\| + 1e-3 × ortalama\|z\| (kırpma sınırındaki eşitlikler için) |
| LSTM-AE (PyTorch) | 1 katman LSTM, gizli 64; tekrar eden gizli durumla kod çözücü; aynı eğitim ayarları; girdi = host'un son L penceresi (adım 60 sn, sekans anında üretilir) | Sekansın ortalama yeniden yapılandırma hatası; alarm anı = son pencerenin sonu |

- **Tohumlar:** 5 (IF, Dense AE, LSTM-AE): {11, 23, 37, 41, 53}.
- **İş parçacığı:** `torch.set_num_threads(4)`; en fazla 2 eşzamanlı koşu (§7.5 ölçümü).

---

## 7. Skordan alarma: eşik ve alarm bütçesi

- **Alarm olayı (birim):** (host, an) çifti. Akış düzeyinde bir alarm, akışın iç host uç(lar)ına atanır; iç–iç bir akış iki host olayı sayılır (pencere düzeyinde de aynı akış iki host'un penceresine girer). Doğrulama ve testte aynı kural.
- **Atama:** Akış düzeyinde bir alarm, akışın iç host uç(lar)ına atanır. Pencere düzeyinde alarm host'a aittir. Aynı host için ardışık alarmlar **300 sn'lik bekleme süresiyle** tek "alarm olayı"na indirgenir (pencereler örtüştüğü ve akışlar sık olduğu için; akış ve pencere düzeyini karşılaştırılabilir kılar).
- **Bütçe:** B ∈ {1, 5, 20} alarm olayı / saat, **ağ geneli**. Ana bütçe **B = 5**.
- **Eşik:** Her yapılandırma × tohum × bütçe için, doğrulama dilimindeki benign örneklerde saatlik alarm olayı oranı B'ye eşit olacak şekilde seçilir. Test verisi eşik seçiminde kullanılmaz; testteki gerçekleşen yanlış alarm oranı ayrıca raporlanır (eşik kayması).
- **Eşitlik bozma:** Skorlara, doğrulama skor aralığının 1e-9'u büyüklüğünde, sabit tohumlu rastgele (düzgün) bir eklenti yapılır; aynı skorlu örnekler arasında rastgele bir alt küme alarm alabilir. 1e-9'dan yakın skorların sırası değişebilir (pratikte eşitlik). Aksi halde tekrar eden öznitelik vektörleri (özellikle IF) bütçenin tutturulmasını engeller.
- **Sınırlılık:** 2017'de doğrulama süresi kısadır (akış ~3,5 sa, pencere ~1,5 sa); B = 1'de eşik ~1–3 alarm olayına dayanır. Testte gerçekleşen yanlış alarm oranı bu yüzden ayrıca raporlanır.
- **Duyarlılık:** Bütçe 100 host başına normalize (2017 ve 2018 ağ boyu farkı için).

---

## 8. Metrikler

### 8.1 Birincil

1. **TTD (epizod düzeyi):** `TTD = t_a − t_0`.
   - `t_a`: Epizodun **doğru alarm alanında** görülen **ilk eşik aşımının** (alarm örneği) anı. Doğru alarm alanı (K45, K46): özne için `[t_0, t_end + G]`; iç karşı taraf için `[max(t_0, ilk temas), son temas + G]`; **G = 360 sn** (en uzun dışa verme gecikmesi 300 sn + pencere kovası 60 sn; son saldırı akışının alarmı epizod bitişinden sonra doğar). Geniş kural (bütün host'lar `[t_0, t_end + G]`) duyarlılıktır. Bekleme süresi (§7) sadece bütçe ve yanlış alarm sayımında kullanılır; TTD'de kullanılmaz (aksi halde saldırı öncesi zararsız bir alarm, saldırının ilk alarmını yutar ve TTD bütçeyle monoton olmaz). Alarm anı = akışın dışa verilme anı (K35) / ara kayıt anı / pencere sonu.
   - Doğru alarm alanında hiç eşik aşımı yoksa epizod **tespit edilmemiştir** (TTD = ∞). Epizod bütünüyle gözlendiği için sansür yoktur; epizodun bitişi tespit fırsatının sonudur (competing event). Kaplan–Meier bu yüzden kullanılmaz (tespit edilmeyenlerin ileride tespit edileceğini varsayar ve tespiti olduğundan iyi gösterir) (K45).
   - Raporlama: **kümülatif tespit eğrisi** F(t) = t'ye kadar tespit edilen epizod oranı; **RMST_τ = ortalama min(TTD, τ)** (tespit edilmeyen = τ; τ = 15 dk ve 60 dk; = ∫₀^τ (1 − F)); 1, 5, 15, 60 dk içinde tespit oranı; epizod tespit oranı. Epizodun fırsat süresi (`t_end + G − t_0`) tabloda verilir.
2. **FA/saat ve recall@bütçe** (sınıflandırma anlamında FPR değildir): Test günlerinde gerçekleşen yanlış alarm olayı / saat (hiçbir epizoda atanamayan ve ignore sınıfına düşmeyen alarmlar); örnek düzeyinde recall (alarm alan saldırı örnekleri / saldırı örnekleri; ignore hariç).

3. **Şans kontrolü (K49):** Her yapılandırma × bütçe için alarm anları test günü içinde rastgele dairesel kaydırılır (200 kez; host'lar ve alarmların zamansal kümelenmesi korunur); kaydırılmış tespit oranının ortalaması ve %95'liği raporlanır. Gözlenen tespit oranı şans düzeyinin üstünde değilse "tespit" yorumlanmaz (özellikle uzun epizodlar: 2018 Bot ~5,5 sa, Thu Infiltration ~5,75 sa).

### 8.2 İkincil

- **Operasyonel TTD:** bekleme süresi uygulanmış ilk alarm olayının anı (analistin gördüğü ilk alarm); aynı doğru alarm alanıyla.
- PR-AUC, ROC-AUC (örnek düzeyi, ignore sınıfları hariç; örtüşen pencereler bağımsız değildir, betimsel), bütçe eşiğinde F1.

### 8.3 Maliyet (AS4)

Eğitim süresi, çıkarım hızı (örnek/sn), tepe RAM.

### 8.4 Açıklanabilirlik (AS5, F7)

IF: TreeSHAP; ECOD: boyut katkıları; AE'ler: öznitelik bazlı yeniden yapılandırma hatası + örneklem üzerinde Gradient SHAP. Kararlılık: tohumlar arası Spearman sıra korelasyonu.

---

## 9. İstatistik (K25)

- **Analiz birimi:** Epizod (TTD, tespit oranı); gün × yapılandırma (FA/saat).
- **Tohumların birleştirilmesi:** Epizod başına beş tohumun medyan TTD'si (tespit edilmeyen = ∞; tohumların çoğunluğunda tespit yoksa epizod tespit edilmemiş). Tohumlar bağımsız örnek sayılmaz; tohumlar arası aralık ayrıca verilir.
- **Birincil uç nokta:** B = 5'te **RMST₆₀ farkı** (eşleştirilmiş, aynı epizodlar). Hipotez aileleri ve testler (Holm her ailede ayrı):
  - AS1 (H1): Zeek − NFStream; akış {IF, ECOD, AE} + pencere {IF, ECOD, AE, LSTM} = 7 test.
  - AS2 (H2a): pencere − akış; görünüm {Zeek, NFStream} × {IF, ECOD, AE} = 6 test, sadece derin katman epizodları (C2, iç keşif/Infiltration). (H2b): LSTM-AE − Dense AE (pencere), iki görünüm = 2 test. AS2 ailesi toplam 8 test.
  - AS3: betimsel (çıkarım birimi gün; 2017'de 4 test günü). İkincil uç noktalar (tespit oranı, 15 dk ufku, FA/saat) betimseldir.
  - Havuz: 2017 (23) + 2018 (11) test epizodları birlikte; veri seti bazında ayrıca betimsel.
- **Eşleştirilmiş karşılaştırmalar:** Aynı epizodlar üzerinde iki yapılandırmanın RMST farkı ve tespit oranı farkı; **epizod düzeyinde küme bootstrap**, 10.000 yeniden örnekleme, %95 güven aralığı.
- **Kampanya bağımlılığı:** Aynı kampanyanın epizodları bağımsız değildir (2018 Fri Bot 10 epizod = 1 kampanya). Güven aralıkları "gözlenen kampanyalara koşullu" yorumlanır; ayrıca kampanya bazlı tablo ve **bir kampanyayı dışarıda bırakma** (LOCO: kampanya = gün × saldırı ailesi) ile sonucun tek bir kampanyaya dayanmadığı gösterilir.
- **Anlamsız farklar:** "Fark yok" iddia edilmez; güven aralığının genişliğiyle yorumlanır (eşdeğerlik testi yapılmaz).
- **Çoklu karşılaştırma:** Her AS kendi ailesi; aile içinde Holm düzeltmesi.
- **Etki büyüklüğü:** Epizod başına TTD üzerinde Cliff's delta (tespit edilmeyenler τ = 60 dk'ya eşitlenerek).
- **Az epizodlu aileler:** Aile bazında sadece betimsel; çıkarım birleşik epizod havuzunda (2017 + 2018 ayrı ayrı ve birlikte).
- **Anlamlılık düzeyi:** α = 0,05 (Holm sonrası).

---

## 10. Duyarlılık analizleri (önceden listelenmiş)

1. Attempted: benign / saldırı (K17r).
2. Çıkarımsal saldırı (K33 R1): pozitif (ana) / ignore.
3. Onarılmış dosyalar (K31): dahil (ana) / `fix_status ≠ ""` kayıtları hariç.
4. Dışa verme gecikmesi (K35): açık (ana) / kapalı.
5. Epizod Δ: 900 (ana) / 300 / 1800.
6. 2018 güvenlik payı: 60 (ana) / 0 / 30 / 120 dk.
7. Bütçe: B = 5 (ana) / 1 / 20; 100 host başına normalize.
8. Pencere: R3/attempted ağırlıklı pencerelerin dışlanması (K34).
9. 2018 LODO (Wed testi).
10. Doğru alarm alanı: temas aralığı (ana) / geniş host kümesi (K46).
11. Kampanya LOCO (§9).
12. **Eğitim bütçesi ×4** (AE ve LSTM; `--epochs 200 --patience 10`; tohum 11; bütün katlar ve görünümler; ana yapılandırmalar): B=5'te RMST₆₀ ve tespit oranı ana sonuçla karşılaştırılır. Ana sonuç değişmez; fark raporlanır.

---

## 11. Pilot ve doğrulama (plan dondurulmadan önce; test metriği YOK)

1. **Çalışma testi:** Her dedektör, her yapılandırmada sadece eğitim + doğrulama verisinde; süre, RAM, doğrulama yanlış alarm oranları.
2. **Değerlendirici doğrulaması:** Doğrulama dilimine **yapay epizodlar** eklenir (bilinen başlangıç/bitiş, bilinen alarm anları); TTD, tespit edilmeme, G payı, temas aralığı, bekleme süresi ve ignore kurallarının beklenen değerleri ürettiği birim testlerle gösterilir.
3. **Eşik testi:** Doğrulamada ayarlanan eşiğin doğrulamada B'yi tutturduğu.
4. **Eğitim bütçesi (pilot):** `val_loss_history` incelenir. v0.10'daki "son 10 epoch'ta > %1 iyileşme → 100 epoch" kuralı pilotta yetersiz çıktı (2017 W300 Dense AE: ~10 adım/epoch, 50 epoch'ta son 10 epoch iyileşmesi %12,9; LSTM %2,1) ve gradyan adımı tabanlı bütçeyle (K50, §6) değiştirildi. K50 ile tavana dayanan koşularda son 10 epoch iyileşmesi hâlâ > %1 ise bu raporlanır (sınırlılık); ayrıca değişiklik yapılmaz.
5. Bu adımlarda planın değiştirilmesi gerekirse değişiklik bu sürümde (v0.9 → v1) yapılır; v1 etiketinden sonra §12 işler.

### 11.5 Pilot özeti (dondurma anı, 8 Kasım 2026; yalnız eğitim/doğrulama)

- **Kapsam:** 54 yapılandırma × tohum 11. IF, ECOD, maxz: 36/36. AE/LSTM (K50 + K51 ortamıyla): 12/18 tamamlandı, hiç SIGILL yok; kalan 6 koşunun (2018 fold2 iki LSTM, 2018 dört akış AE) doğrulama bilgisi F6'nın tohum-11 koşularından alınır (aynı kod, aynı tohum; test skorları ayrıca üretilir). Dondurma bu 6 koşu beklenmeden yapıldı: kalan bilgi plan kararlarını değiştirmez (aynı yapılandırmaların diğer katları tamam), F6 sonuç vermeden önce bunları zaten üretir.
- **Bütçe:** Doğrulamada gerçekleşen alarm olayı/saat B=5'te 4,67–5,00 (2017 pencere 1,5 sa doğrulamada 1/1,5 sa çözünürlük).
- **Eğitim süresi/yakınsama:** 2017 LSTM erken durdu (192 ve 233 epoch; K50 bütçesi). Büyük veri koşularında 50 epoch tavanı bağlayıcı: son 10 epoch'ta doğrulama kaybı %4,5–7,4 azalıyordu (2018 AE/LSTM, 2017 akış AE). Karar (§11.4 kuralı): ana sonuçlar **sabit hesaplama bütçesiyle** (50 epoch; bu, AS4 maliyet sorusunun da parçası); bunun tespite etkisi önceden kayıtlı **duyarlılık 12** ile ölçülür.
- **Süre/bellek:** 2018 LSTM 50 epoch ~50 dk (fold1); 2018 akış AE ~35–45 dk; 2018 akış koşularında tepe RSS ~40 GB (test yüklemesiyle daha yüksek) → aynı anda en fazla bir 2018 akış koşusu.
- **Değerlendirici doğrulaması (11.2):** Gerçek doğrulama skorlarına yapay epizod eklenerek yapılacak sınama, **test metrikleri hesaplanmadan önce** (`evaluate_runs.py` ilk kez çalıştırılmadan) tamamlanır. Bu sınama değerlendiricide değişiklik gerektirirse sapma kaydına yazılır; test skorları bu sırada okunmaz.

---

## 12. Sapma kaydı

| Tarih | Değişiklik | Gerekçe | Sonuçlara görülmeden önce mi? |
|---|---|---|---|
| 2026-12-21 (v1.0 sonrası) | **Hata düzeltmesi (K72/K73) ve CTU-13 öznitelik düzeltmesi (K72b); bütün değerlendirmeler yeniden hesaplandı.** K72: `make_splits` blok ızgarası öncesindeki birkaç kayıt (blk = −1 → −1 % 5 = 4) doğrulamaya düşüyor, `val_hours` bunu tam blok sayıyordu → akış bağlamında doğrulama süresi eğitim günü başına bir blok fazla (2017 2,0 → 1,5; 2018 kat 1 3,0 → 2,5; kat 2 5,5 → 4,5 sa); pencere bağlamı etkilenmez (ilk saat ısınma). K73: kırıntı kayıtları kalibrasyon kümesinden de çıkarılır (`validation_support`: süre ve kayıtlar aynı destekten). K72b: beacon dış hedefi = genel IPv4 VE iç önek dışı (CTU-13'te 147.32/16 genel adres alanı; iç DNS vb. dış sayılıyordu); CIC'yi etkilemez. Uygulama: bütün akış koşuları yeniden kalibre (recal.json, tanım K73; K55 dosyaları recal_k55.json), CTU-13 koşuları yeniden eğitildi, `ops/k72_recompute.sh` ile bütün değerlendirme, istatistik, duyarlılık ve şekiller yeniden üretildi; K55 dönemi çıktıları /data/results_k55'te. K84: yeni bölmelerde ızgara öncesi kayıtlar `pre_grid` olarak dışlanır; yayımlanan deneyler `--legacy-grid`. | Bağımsız kod incelemesi. Sonuç (B = 5, 15 birincil test): H2b değişmez (+16,5 / +28,0 dk, p_H < 0,001); H1'de Holm-anlamlılık deseni aynı (pencere ECOD, pencere LSTM), akış IF farkının işareti döner (anlamsız); H2a'da NFStream AE pencere − akış −13,2 → −18,5 dk, p_H 0,274 → 0,027 (anlamlı hale gelir), NFStream ECOD +17,7 → +14,7 dk (p_H 0,001; anlamlı kalır). Akış FA medyanı hedefe yaklaşır. CTU-13 (K72b): ağ geneli skorda kalibre eşikte AE tespiti 0,30 → 0,73 (FA 5,7 → 12,1/sa), eşit FA'da 0,27 → 0,30; diğerleri ≈ aynı. Host-göreli skorda eşit FA'da ECOD ve kural 10/10, AE 0,97, IF 0,8, Deep SVDD 0,43 → 0,57, max-|z| 0 → 0,4. Kapsam notları (K90): (i) açıklama sadakati (K61, `*_xaif` koşuları) alarm kümesini eğitim anındaki eşikle seçer; akış modellerinde bu K73 öncesi eşiktir ve yeniden hesaplanmadı (yalnız alarm kümesinin bileşimini etkiler; etkinin büyüklüğü ölçülmedi; makalede bu kapsam açıkça belirtildi). (ii) `k65_compare` (Deep SVDD, kural, inceltme, kirli eğitim, ortak öznitelik, sekans AE, son pencere tabloları) yeniden hesaplamada atlanmıştı: `order_jobs` post işlerinin kendi aşamasını (`k65_post`) seçilmemiş sayıyordu; düzeltildi, `k72_recompute.sh`'a adım ve `export_artifacts` REQUIRED listesine eklendi. Makale sayıları bu çıktılardan (yayın artefaktlarıyla aynı girdiler) üretildi. | Hayır (sonuçlar görüldükten sonra; tanımın doğru uygulanması — K55 gibi). İki sonuç seti saklanır. |
| 2026-12-21 (v1.0 sonrası) | **Keşifsel (K71): LSTM ısınması / ortak destek.** LSTM bir host'u L = 30 pencerelik geçmişten sonra skorlar; önceki pencereler NaN ve değerlendirmeden düşer. `scripts/check_common_support.py`: (1) özne host'un LSTM skoru oluşmadan başlayan epizodlar; (2) yoğun AE'nin aynı eşiklerle yalnız LSTM'in de skorladığı pencerelerde (gün, host, zaman) yeniden değerlendirilmesi. Ayrıca makale metni düzeltmeleri: eğitim bütçesi (5.000 adım hedefi, 500 epoch üst sınırı; ×4 kolu 18 yapılandırmanın 14'ünü değiştirir), akış eğitim sınırı (1 milyon), 2017 doğrulama süresi (pencere 1,25 / akış 2 sa), K55 oranı (×1,2–2,4; medyan 1,8), kâhin eşik tanımı ('en fazla 5/sa'). | Bağımsız kod incelemesi (hakem sorusu: gecikme ısınma etkisi mi?). Sonuç: ısınmada başlayan epizod 2/34; yoğun AE pencerelerinin %94'ü kalır; RMST60 farkı Zeek 16,5 → 16,2, NFStream 28,0 → 27,7 dk (birincil fark yeniden üretildi). Gecikme ısınma etkisi değil. Çıktı `stats3/common_support_*.csv`. | Hayır (sonuçlar görüldükten sonra; birincil testler değişmez) |
| 2026-12-20 (v1.0 sonrası) | **Tanı (K70): kâhin eşik araması.** `explore_runs.oracle_threshold` ikili arama kullanır ve yanlış alarm olayı sayısının eşikle monoton değiştiğini varsayar; 300 sn bekleme süreli olay birleştirme ve epizod sınıflandırması bu varsayımı bozabilir (eşik düşünce olaylar birleşebilir ya da sınıf değiştirebilir). `scripts/check_oracle.py` ile 174 ana koşuda saklanan eşik yeniden üretildi (FA/sa birebir); sınırlı yerel duyarlılık: eşiğin altında en fazla 2.000 aday (art arda 200 ihlalde durur), üstünde en fazla 2.000 örneklenmiş aday (19 koşuda üstteki aday sayısı 2.000'i aşıyor; en fazla 41.397). Kanıt değil, sınırlı tarama. | Bağımsız kod incelemesi (sentetik karşı örnek). Sonuç: bütçeyi karşılayan daha düşük eşik 1/174 koşuda var (cic2018_fold1_nfstream_W300L30_lstm_s11; tespit oranı aynı, o koşunun RMST60'ı 1,0 dk düşük; epizod düzeyinde tohum medyanı değişmiyor); örneklenen üst eşiklerde bütçe aşımı yok. Yayımlanan kâhin sonuçları korunur; çıktı `explore3/oracle_check.csv`. | Hayır (sonuçlar görüldükten sonra; yalnız tanı, sonuç değişmedi) |
| 2026-12-14 (v1.0 sonrası) | **Ek deney (K69 B11), keşifsel; birincil testler değişmez: host-göreli skor.** `train_detect --host-rel` (yalnız pencere, sekans dışı dedektörler): taban = host'un EĞİTİM satırlarındaki ham skorların medyanı ve 1,4826·MAD'ı; < 10 eğitim satırlı host'lar havuzlanmış taban; δ = pozitif host MAD'larının medyanı; r = (s − medyan_h)/(MAD_h + δ); eşikler r ile doğrulamada aynı bütçe ve beklemeyle; kardeş koşu `<run_id>__hrel` (aynı model). Kapsam: CTU-13 s09 + CIC-2017 f17 + CIC-2018 fold1/fold2, Zeek ve NFStream; IF/AE/Deep SVDD × {11, 23, 37}, ECOD/max-\|z\|/rule_beacon × 11; etiket `k65hrel` (ham skorlar yeniden üretilir ve ana koşularla karşılaştırılır). Önceden belirlenen okuma: CTU-13'te tespit, ≤ 15 dk, RMST₆₀, host permütasyonu, eşit FA; CIC'de kat başına ortalama ΔRMST₆₀ (hrel − ham) ≤ +5 dk (kalibre ve kâhin); grup kırılımı. Tasarım notu: `05_revizyon_K65/ctu13/02_B11_tasarim.md`. Commit `2def711`. | CTU-13 pilotunda ağ geneli bütçe kronik aykırı arka plan host'larına gitti; teşhiste host'un kendi doğrulama skorlarına göre standartlaştırılmış skor botları üst sıralara taşıdı. | **Hayır** (CTU-13 pilot sonuçları görüldükten sonra; B11'in kendi sonuçları görülmeden önce) |
| 2026-12-14 (v1.0 sonrası) | **Ek deney (K69), keşifsel: CTU-13 dış doğrulama pilotu.** Senaryo 9 (Neris, 10 bot); veri setiyle dağıtılan Bro conn/dns/ssl kayıtları (yalnız pencere, Zeek). Epizod başı = senaryo README'sindeki enfeksiyon anı (binetflow From-Botnet etiketi VM açılışından başladığı için); saldırı = enfekte VM'nin başlattığı, karşı ucu iç ağ dışında, enfeksiyondan sonraki akış; VM'nin diğer akışları enfeksiyondan sonra yoksay (`uncertain`); diğer her şey benign. Tek gün içinde zaman kesimi (yerel 14:19): test sonrası, doğrulama son 30 dk, eğitim öncesi; ısınma ana protokoldeki gibi. Host evreni ölçütü (MIN_OUT) veriye bakılarak ama dedektör sonuçlarından önce belirlendi (yalnız yanıtlayan iç IP / başlatan > 5 ise 1; sonuç 0,19 → 0). IF/ECOD/AE/Deep SVDD × {11, 23, 37}, max-\|z\|, rule_beacon; değerlendirme `evaluate_runs`, `explore_runs`, normal host'larda FA. Sonuçlar görüldükten sonra teşhis betiği (`ctu13_diag.py`: host sıralamaları, öznitelik yüzdelikleri, kural çiftleri) eklendi. Kod: `ctu13_prepare.py`, `ctu13_splits.py`, `ctu13_report.py`, `run_ctu13.sh`; 6 betikte `ctu13` kimliği (ana veri kümelerinde birebir aynı çıktı). Commit `6302564`, `2def711`. | Tasarıma katılmamış bir C2 ailesinde ve gerçek ağ arka planında dış doğrulama (hakem sentezi 2; öznitelik tasarımı geçerlilik tehdidi V1). | **Evet** (pilot tasarımı ve etiketleme, dedektör sonuçlarından önce; teşhis betiği sonra) |
| 2026-12-13 (v1.0 sonrası) | **Ek analiz ve deneyler (K65 R2 + ESWA paketi), keşifsel; birincil testler değişmez:** V19 tutarlı yanlış alarm kapsamı (`explore_runs --fa-incl-ignore`: akışta yoksay sınıfına düşen alarmlar da yanlış sayılır); V20 B = 5'te alarm olayı kesinliği, epizod duyarlılığı, F1 ve B ∈ {1, 5, 20} bütçe taraması (AMOC benzeri); V21 H2b için üstünlük-yokluğu (LSTM − AE farkının %90 bootstrap GA alt sınırı > −5 dk); V23 son pencere skoru (`train_detect --last-step`; LSTM tohum 11, aeseq 11/23/37; eşikler bu skorla doğrulamada yeniden; `__last`); V24 Deep SVDD (sapmasız 64-32-16, LeakyReLU, merkez ilk ileri geçişten; Adam 1e-4, ağırlık sönümü 1e-6; iki bağlam; tohum 11, 23, 37). Commit `854d2e3`, `57dc139`. | 2. tur hakem simülasyonu (`Hakem_Raporlari_Sentezi_2_20261213.md`): FA kapsamı asimetrisi, çalışma noktası ölçütleri, "anlamlı değil ≠ eşdeğer", gecikmenin kaynağı, güncel derin model eksikliği. | **Hayır** (ana sonuçlar görüldükten sonra; kendi sonuçları görülmeden önce) |
| 2026-12-12 (v1.0 sonrası) | **Ek deneyler (K65, Faz 2), keşifsel; birincil testler değişmez:** B6 C2 inceltme — 2018 Cuma'da bot ↔ C2 akışlarından bot başına en fazla k sn'de bir başlangıç tutulur (k ∈ {60, 300, 900}; ayrıca k = 300 ± %50 jitter; k0 = inceltmesiz kontrol), pencere ve beacon öznitelikleri inceltilmiş akışlardan yeniden üretilir, fold2 modelleri aynı eğitimle skorlar (`k65_thin_c2.py`, `train_detect --test-variants`); B7 etiket destekli dışlama olmadan eğitim (`make_splits --no-exclusion --suffix _nx`; fold1, fold2); B8 sekans girdili yoğun otomatik kodlayıcı (`aeseq`, son L pencere düzleştirilir; L ∈ {10, 30}; tohum 11, 23, 37); B9 ortak öznitelik (`--common`; sensöre özgü DNS/TLS pencere sütunları atılır, adça ortak 23 öznitelik kalır — bayt ve servis tanımları sensöre göre farklı olduğu için yalnız DNS/TLS ayrıştırmasının payını ayırır); kuyrukta değerlendirmeler `k65_post`, karşılaştırma `k65_final` aşamasında; B10 kural tabanlı güvenlik göstergeleri (`rule_fail`, `rule_fanout`, `rule_beacon`, `rule_period`; aynı B=5 doğrulama kalibrasyonu). Kuyruk `scripts/run_k65.py`, karşılaştırma `scripts/k65_compare.py`. | Dış inceleme (hakem simülasyonu): "C2 sinsi değil" (2018 yoklama hızı ~34/dk), üretimde etiket destekli temizlik yapılamaz, LSTM farkı mimariden mi geçmiş uzunluğundan mı, sensör etkisinin öznitelik içeriği ↔ akış semantiği payı, gözetimsiz modelin basit güvenlik göstergelerine katkısı. | **Hayır** (sonuçlar görüldükten sonra; keşifsel) |
| 2026-12-12 (v1.0 sonrası) | **Ek analizler (K65, Faz 1), sapma değil:** hakem simülasyonu sonrası tamamlayıcı özetler (`scripts/k65_*.py`, `ops/k65_faz1.sh`): A1 kâhin eşikte eşleştirilmiş birincil testler (`stats_main --variant oracle`, explore3); A3 alarm sınıf kırılımı (akışta ignore sınıfı örneklere düşen alarmlar, pencerede ignore ağırlıklı saldırısız pencerelere düşen yanlış alarmlar); A4 eşleştirilmiş sıra-iki serili etki büyüklüğü + epizod ve kampanya düzeyinde işaret çevirme p'si + Wilcoxon; A5 tohum değişkenliği (plan §9'daki "tohumlar arası aralık"); A6 RMST τ ∈ {15, 30, 60, 120} (plan §8.1'deki τ = 15 dahil); A7 LSTM L'nin doğrulama kaybıyla etiketsiz seçimi; A9 telemetri hacmi ve offline sensör süresi; A10 ×4 eğitim bütçesinin eval3 kurallarıyla tekrarı. Birincil testler, tanımlar ve Holm aileleri değişmez. | Dış inceleme (hakem simülasyonu; `Hakem_Raporlari_Sentezi_20261212.md`): p tanımının ve eşleştirilmiş etki büyüklüğünün eksikliği, eşit alarm maliyeti, planda olup raporlanmayan tohum aralığı ve RMST₁₅, akış–pencere FA asimetrisi, "ayarlanmamış LSTM" itirazı. | **Hayır** (sonuçlar görüldükten sonra; keşifsel/betimsel) |
| 2026-11-07 (v0.9 içinde, dondurma öncesi) | Train/val: "günün son %20'si" → aralıklı 30 dk bloklar (K40); purge W ile sınırlı | Son %20 akşam saatlerine (yerel 17–19) düşüyor; 2018 Wed'de val payı akışta %4, pencerede %1 kaldı; eşik sakin trafikte ayarlanıp gündüz testinde bütçeyi sistematik aşardı. Test günleri hâlâ eğitim günlerinden sonra. | Evet (hiçbir test metriği hesaplanmadı) |
| 2026-11-07 (v0.9 içinde) | ECOD: PyOD yerine endüktif kendi uygulaması | PyOD'un `decision_function`'ı ECDF'i eğitim + skorlanan veri birleşiminden hesaplar (skor, test dağılımına bağımlı olur); ayrıca ek bağımlılık (numba) gerekmez. Algoritma aynı (Li vd., 2023). | Evet |
| 2026-11-07 (v0.9 içinde) | TTD alarm olayından değil ilk eşik aşımından (§8.1) | Sentetik testte B=20'nin TTD'si B=5'ten uzun çıktı: bekleme süresi saldırı öncesi alarmla saldırının ilk alarmını birleştiriyordu. | Evet (sentetik veri) |
| 2026-11-08 (v0.10, dondurma öncesi) | TTD/doğru alarm alanına G = 360 sn payı; KM yerine kümülatif tespit eğrisi ve RMST = ort. min(TTD, τ) (K45) | Alarm, dışa verme anında doğar; son saldırı akışının alarmı epizod bitişinden sonra gelir ve kısa epizodlarda NFStream'i (idle 120 sn) sistematik cezalandırırdı. `classify_events` saldırı örneğini zamandan bağımsız doğru sayarken TTD saymıyordu (tutarsızlık). Epizodlar bütünüyle gözlendiği için sansür yok; KM tespiti iyimser gösterir. Dış inceleme (GPT) + kod incelemesi. | Evet (hiçbir test metriği hesaplanmadı) |
| 2026-11-08 (v0.10) | Karşı taraf host için doğru alarm alanı = kendi temas aralığı + G (K46); geniş kural duyarlılıkta | 2018 Thu Infiltration epizodu 23 host × 345 dk; geniş kuralda bu host'lardaki herhangi bir zararsız alarm TP/TTD olurdu. | Evet |
| 2026-11-08 (v0.10) | LSTM eğitim sekanslarının bütün geçmişi train bölmesinde; sekans gün sınırını aşmaz (K47) | Önceki kural sadece saldırı penceresini dışlıyordu; val pencereleri eğitim sekanslarına girebiliyordu. | Evet |
| 2026-11-08 (v0.10) | Birincil uç nokta ve Holm aileleri sayıldı; kampanya LOCO; FPR → FA/saat; operasyonel TTD ikincil; şans kontrolü ve `maxz` referansı (K48, K49) | Araştırmacı serbestlik derecesini kapatmak; sahte replikasyon (Bot); "tespit" iddiasını şans düzeyine karşı sınamak. | Evet |
| 2026-11-08 (v0.10) | AE/LSTM eğitim bütçesi epoch yerine gradyan adımıyla (K50) | Pilot (sadece val kaybı): 2017 W300 Dense AE 50 epoch'ta ~500 adım aldı, son 10 epoch'ta val kaybı %12,9 düşüyordu (az eğitilmiş); 2018 aynı 50 epoch'ta ~20–100 bin adım alıyor. Büyük veride davranış değişmez. | Evet (sadece doğrulama kaybı) |
| 2026-11-08 (v0.10) | PyTorch koşularında `MKL_ENABLE_INSTRUCTIONS=SSE4_2` + MKL dağıtıcısının tek iş parçacığında ısıtılması (K51); bütün AE/LSTM pilot koşuları bu ortamla yeniden | Pilotta 3 koşu SIGILL ile öldü: MKL VML `sSqrt` (HA) çekirdeği AVX'siz X5650'de `vstmxcsr` (AVX) çalıştırıyor. Hesaplama ortamı değişikliği; yöntem değişmedi. | Evet |
| 2026-11-15 (v1.0 sonrası) | **Hata düzeltmesi (K59): test süresi.** Yanlış alarm/saat paydası gün başına (max − min) yerine **örnek bulunan farklı dakika sayısı / 60**; şans kontrolü gün sınırları %0,1–%99,9 yüzdeliklerinden. 2018 Cuma akış skorlarında bir gün önceye düşen aykırı zaman damgaları süreyi ~24 sa şişiriyordu (Perşembe teşhisinde "saat 24" kaymasıyla görüldü) → Cuma akış FA/saat'i olduğundan düşük. TTD ve tespit oranları etkilenmez. Etkilenen değerlendirmeler yeniden çalıştırılacak. | Belirti teşhis çıktısında görüldü. | **Hayır** (sonuçlar görüldükten sonra bulundu; tanım değişmedi, "test süresi" doğru ölçülüyor) |
| 2026-11-18 (v1.0 sonrası) | **Ek analiz (K60), sapma değil: eşik taşınabilirliği raporlaması.** Sonuç tablolarında testte gerçekleşen FA/saat her zaman verilir; yapılandırma karşılaştırmaları kalibre eşik + kâhin eşit-FA + günler arası kalibrasyon (xcal, §11.7 A4) ile birlikte yorumlanır. Birincil testler, eşik tanımı ve Holm aileleri değişmez. | xcal: Per'de kalibre eşikle 2018 Cuma'da FA hedefe yaklaşıyor, AE/LSTM yavaşlıyor; ana sonuçlardaki pencere AE/LSTM hızının bir kısmı bütçe aşımından. | **Hayır** (sonuçlar görüldükten sonra; yalnız raporlama ve yorum) |
| 2026-11-18 (v1.0 sonrası) | **Ek analiz (K61), sapma değil: AS5 açıklama sadakati.** §8.4 kararlılık ölçütlerine silme testi eklenir (en katkılı k öznitelik eğitim medyanına ↔ rastgele k; `win_k`, alarm kümesinde eşik altına düşme oranı). Tohum 11, ana yapılandırmalar yeniden eğitilir (`xaif`; ana sonuçlara karışmaz). | Kararlılık doğruluğu ölçmüyor. | **Hayır** (betimsel ek; birincil testlere dokunmaz) |
| 2026-11-18 (v1.0 sonrası) | **Ek analizler (K63), sapma değil:** duyarlılık 3/8'in uygulama tanımı (`nofix`: onarılmış PCAP akışları; pencerede böyle akış içeren pencere — üst sınır; `noign`: m_ignore_n > 0,5·m_flows ve saldırısız pencere; dışlanan örnek değerlendirmeden tamamen çıkar, FA paydası kalan süre); keşifsel: kampanya küme bootstrap'i, saldırı öncesi negatif kontrol, kayan pencereyle etiketsiz yeniden kalibrasyon (2 sa / 30 dk), Zeek ara kayıtsız kol (`nosnap`), silme testinde TP/FP ayrımı. Birincil testler ve tanımlar değişmez. | Dış inceleme (sahte bağımsızlık, eşik taşınabilirliği, host kimliği artefaktı). | **Hayır** (sonuçlar görüldükten sonra; keşifsel) |
| 2026-11-15 (v1.0 sonrası) | **AS5 yöntemi (K57):** IF için TreeSHAP yerine **yerel DIFFI-benzeri** katkı (yol üzerindeki her bölünmeye (1/yol uzunluğu) × (1 − n_çocuk/n_düğüm)); ECOD kendi boyut katkıları; AE/LSTM öznitelik başına yeniden yapılandırma hatası (Gradient SHAP yok); maxz \|z\|. Açıklanan örnekler: B=5'i aşan en yüksek skorlu 1.000 test örneği ∪ sabit tohumla seçilen 1.000 saldırı örneği; 3 tohum (IF/AE/LSTM). Kararlılık: küresel önem Spearman + saldırı örneklerinde ilk-5 Jaccard (`xai_summary.py`). | `shap`/numba bağımlılığı AVX'siz işlemcide ve kilitli ortamda risk; DIFFI ağaç yapısından deterministik ve ek bağımlılıksız; AE'de öznitelik başına hata literatürde yaygın. XAI bu kararlardan önce hiç çalıştırılmadı. | Evet (AS5 sonuçları görülmeden) |
| 2026-11-15 (v1.0 sonrası) | **Uzun kuyruk (K58):** LODO (duyarlılık 9; Thu+Fri → Wed; LSTM yok), günler arası kalibrasyon (xcal; Wed eğitim, eşik Thu benign, test Fri; aynı model iki eşik: `report.json` aynı gün doğrulama, `cal.json` ertesi gün), hedef port ablasyonu (akış IF + AE, `--dport`), güvenlik payı 0/30/120 dk (duyarlılık 6; 2018, IF/ECOD/AE, tohum 11), LSTM L ∈ {10, 50} (5 tohum), 100 host başına bütçe (duyarlılık 7; `recalibrate.py --per100`). Değerlendirmeler aşama bitince otomatik. Ayrı etiketler (`lodo`, `xcal`, `guard`, `dport`, `abl`) ana kümeye karışmaz; `stats_main.py` yalnız ana katları (f17, fold1, fold2) okur. | Planlı duyarlılık/ablasyonların uygulanışı + §11.7 A4. | Evet (bu analizlerin sonuçları görülmeden) |
| 2026-11-15 (v1.0 sonrası) | Duyarlılık 4 (dışa verme gecikmesi kapalı) ve 5 (Δ = 300 / 1800) uygulanışı: `evaluate_runs.py --nodelay` (yalnız akış bağlamı; alarm anı = son paket; öznitelikler gecikmeden bağımsız olduğu için yeniden eğitim yok) ve `--delta`; eşikler K55. Pencere bağlamında gecikmesiz kol öznitelik yeniden üretimi gerektirir → ayrı iş. `stats_main.py` alt küme analizinde (ör. yalnız akış) eksik yapılandırmalı testleri atlar. | Uygulama ayrıntısı. | Evet (bu duyarlılıkların sonuçları hesaplanmadan önce) |
| 2026-11-15 (v1.0 sonrası) | Duyarlılık 1 (K17r) uygulama düzeltmesi: "attempted = saldırı" kolunda epizodlar attempted akışlar dahil yeniden tanımlanır (`episodes.py --with-attempted` → `episodes_<ds>_d900_att.parquet`; `episodes_with_hosts(attempted=True)`; `evaluate_runs.py` bu kolda bu epizodları kullanır). İlk uygulamada epizodlar ana tanımdan alındığı için kol yalnız örnek düzeyi metrikleri değiştiriyordu (TTD birebir aynı çıktı). Duyarlılık 2 (çıkarımsal saldırı ignore) ve "attempted = benign" kolları tasarım gereği epizodları değiştirmez (epizodlar CNS2022 gerçek saldırı akışlarından); etkileri yalnız örnek düzeyinde ve yanlış alarm sayımında. | Plan §10 madde 1'in tanımına uyum ("epizod ilk denemede başlar", K17r). | Kısmen (diğer kolların sonuçları görüldükten sonra fark edildi; tanım değişmedi) |
| 2026-11-15 (v1.0 sonrası) | AS3 uygulanışı (`scripts/as3_eval.py`; plan §1 ve §9'da betimsel olarak kayıtlı): orijinal etiket kolunda örnek sınıfı K20r aktarımından (unmatched/uncertain → ignore), pencere sınıfı host'un (E−W, E] aralığında dışa verilen orijinal-saldırı akışından, epizodlar orijinal-saldırı Zeek akışlarından ana tanımla (özne kuralı, Δ = 900 sn, temas aralıkları). Eşikler K55 (`recal.json`). | Uygulama ayrıntısı; plan yalnızca "aynı skorlar, iki etiket seti" diyordu. | Evet (AS3 metrikleri hesaplanmadan önce) |
| 2026-11-15 (v1.0 sonrası) | **Keşifsel duyarlılık: bağlam hafızası payı (K56; `scripts/tail_sens.py`, `classify_events(tail=)`).** Pencere bağlamında yanlış alarm sayımı, epizod alanı sonuna +60 dk (beacon geçmişi) eklenerek tekrarlanır; TTD değişmez. | 2018 Cuma'da bot host'larındaki yanlış alarmların hepsine yakını epizod bitişinden sonraki 60 dk'da (Zeek pencere AE 55/57, maxz 43/43; yanlış alarmların %29–39'u); beacon öznitelikleri 60 dk geriye baktığı için saldırı bittikten sonra da yüksek kalıyor. Etiket sınırı hipotezi yanlış çıktı (C2 temasları epizod aralıklarıyla örtüşüyor). | **Hayır** (keşifsel; ana sonuç değişmez) |
| 2026-11-15 (v1.0 sonrası) | **Hata düzeltmesi (K55): doğrulama süresi yanlış hesaplanıyordu; eşikler yeniden kalibre edildi** (`yltez.evaluate.val_hours`, `scripts/recalibrate.py`; yeniden eğitim yok, `scores_val.parquet`'ten). Eski hesap doğrulama örneklerinin değdiği epoch'a hizalı 30 dk kutularını sayıyordu; K40 blok ızgarası epoch'a hizalı olmadığından süre çoğu koşuda ~2 kat fazla çıkıyor, eşik §7'deki "doğrulamada saatte B alarm olayı" yerine ~2 × B'ye ayarlanıyordu (ör. 2017 Monday: 3 doğrulama bloğu = 1,5 sa; akış koşularında 3,5 sa raporlanmıştı). Düzeltme §7'nin tanımını uygular; tanım değişmedi. Eski (hatalı eşikli) değerlendirme `/data/results/eval`, `stats`'ta arşivli; düzeltilmiş sonuçlar `eval2`, `stats2`. | Belirti: testte gerçekleşen FA/saat hedefin 2–7 katı; keşifsel ayrıştırmada FA ≈ B × (süre şişmesi ~2) × (doğrulama→test aşım oranı) ilişkisi görüldü. Pilot ve §11.2 sınaması aynı (hatalı) süreyi kullandığı için yakalamadı. | **Hayır** (test sonuçları görüldükten sonra bulundu). Düzeltmenin yönü sonuçlara göre değil plan tanımına göre belirlenmiştir; her iki sonuç seti raporlanabilir durumda saklanır. |
| 2026-11-15 (v1.0 sonrası) | **Keşifsel analizler eklendi (K53; `scripts/explore_runs.py`):** (a) B=5'te yanlış alarmların ayrıştırılması (ısınma dönemi, gün, host yoğunlaşması, yan etki, doğrulama→test aşım oranı); (b) host permütasyonu şans kontrolü; (c) "kâhin" eşit yanlış alarm karşılaştırması (eşik testte gerçekleşen FA = B olacak şekilde; test etiketleri kullanılır). Ana sonuçlar (§8–§9) değişmez; bunlar ayrı ve "keşifsel" etiketiyle raporlanır. | Ana sonuçlarda testte gerçekleşen FA/saat hedefin 0,3–7,3 katı çıktı (yapılandırmalar eşit alarm hacminde karşılaştırılmıyor); dairesel zaman kaydırması (K49) gün boyu süren epizodlarda (2018 Bot) ayırt edici değil (host'un alarmları kaydırılınca yine epizod içine düşüyor). | **Hayır** (ana sonuçlar görüldükten sonra; bu yüzden keşifsel) |
| 2026-11-14 (v1.0 sonrası) | Değerlendiricide boş sonuç hatası düzeltildi: eşiği aşan hiç test örneği yoksa (ör. B=1) `alarm_hits`/`alarm_events` `day` sütunsuz boş tablo döndürüyor, şans kontrolü `KeyError` veriyordu. Artık boş tablo aynı sütunlarla dönüyor, şans tespit oranı 0. | Çökme düzeltmesi; hesaplama tanımı değişmedi (birim testi eklendi). Etkilenen koşular yeniden değerlendirildi. | Evet (etkilenen koşuların metrikleri hiç hesaplanmamıştı) |
| 2026-11-14 (v1.0 sonrası) | §11.5 bilgi düzeltmesi: pilotta tamamlanmayan koşu 6 değil 4 (2018'in dört akış AE'si); fold2 iki LSTM pilotta K51 ile çökmeden tamamlanmıştı. Değerlendirici sınaması `scripts/verify_evaluator.py` ile (bağımsız referans uygulama + yapay epizodlar + şans kontrolü; yalnız `scores_val`). | Olgu düzeltmesi ve §11.2'nin uygulanışı; yöntem değişmedi. | Evet (test metrikleri henüz hesaplanmadı) |
| 2026-11-08 (v1.0, dondurma) | Pilotun 6 AE/LSTM koşusu beklenmeden dondurma; büyük veride 50 epoch tavanı ana sonuç, ×4 bütçe duyarlılık 12 olarak eklendi | Kalan koşular aynı yapılandırmaların başka katlarıydı ve F6'nın tohum-11 koşuları aynı bilgiyi üretir. Tavan bağlayıcılığı pilotta görüldü (son 10 epoch %4,5–7,4); bütçeyi ana kolda 4 katına çıkarmak F6'yı ~3–4 güne uzatırdı ve tespite etkisi bilinmiyor → önceden kayıtlı duyarlılıkla ölçülür. | Evet (hiçbir test metriği hesaplanmadı) |
| 2026-11-07 (v0.9 içinde) | Eşik ayarında rastgele eşitlik bozma (§7) | Pilotta IF akış düzeyinde eşit skorlu büyük gruplar yüzünden bütçe tutturulamadı (B=5'te 2,86/sa; NFStream'de B=1'de hiç alarm). | Evet (sadece doğrulama verisi) |

---

## 13. Yürütme (F6)

- **İş listesi** (`scripts/run_main.py`, aşama `main`): 3 kat × 2 görünüm × [akış: IF×5, ECOD×1, AE×5, maxz×1; pencere W300: IF×5, ECOD×1, AE×5, LSTM(L30)×5, maxz×1] = **174 koşu**, `--mode full --tag main` (tohumlar {11, 23, 37, 41, 53}; ECOD ve maxz deterministik → tek koşu). Ardından aşama `sens_epochs` (duyarlılık 12; 18 koşu). Ablasyonlar (§3) ve diğer duyarlılıklar ana kuyruktan sonra ayrı aşamalar olarak eklenir.
- **Kaynak:** en fazla 2 eşzamanlı koşu (her biri 4 iş parçacığı); 2018 akış koşuları aynı anda en fazla 1 (bellek). systemd hizmeti (`ops/systemd/yl-main.service`) açılışta kuyruğa kaldığı yerden devam eder; yarım kalan koşu baştan koşulur (sonuç dosyaları yalnızca koşu sonunda yazılır; tamamlanma ölçütü `report.json` + satır sayısı tutan `scores_test.parquet`).
- **Ablasyon aşamaları (15 Kas):** `abl_beacon` (pencere W=300, IF + Dense AE, beacon yok/naif; 120 koşu) ve `abl_W` (W ∈ {60, 900}; IF, ECOD, Dense AE; 132 koşu); tohumlar ana matrisle aynı, `--tag abl`. LSTM sekans uzunluğu (L ∈ {10, 50}), hedef port ve dışa verme gecikmesi ablasyonları sonraki aşamalar.
- **Değerlendirme:** `evaluate_runs.py` ancak 11.2 doğrulaması bittikten sonra, bütün `main` koşuları tamamlanınca çalıştırılır.
