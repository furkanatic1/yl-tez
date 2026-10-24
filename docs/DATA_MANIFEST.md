# Veri manifestosu (DATA_MANIFEST)

> Üretim: 2026-10-24 18:06 UTC · `scripts/make_manifest.py` · Kaynak dizin: `/data/raw`  
> Disk (/data): 215.7 GB / 633.0 GB kullanılıyor (%34)

Hash'ler bu betikte hesaplanmaz; indirme sonrası üretilen hash dosyalarından ve bütünlük log'larından okunur. **Resmi** = veri sağlayıcının yayımladığı hash; **yerel** = indirme sonrası bizim ürettiğimiz hash (sağlayıcı checksum yayımlamıyor). İndirme tarihi = dosya mtime (UTC).

## CIC-IDS-2017 ham PCAP (gerçek biçim pcapng)

- **Kaynak:** https://cicresearch.ca/CICDataset/CIC-IDS-2017/ → PCAPs/ (UNB; form + Token çerezi)
- **Atıf:** S18
- **Dosya sayısı:** 5

| Dosya | Boyut (bayt) | İndirme (mtime) | Hash | Doğrulama | İçerik |
|---|---|---|---|---|---|
| `cic-ids2017/Friday-WorkingHours.pcap` | 8,839,309,056 | 2026-10-18 21:51 | MD5 resmi: `7366c552425956e610bd69f57feb7e7a` | md5sum -c OK |  |
| `cic-ids2017/Monday-WorkingHours.pcap` | 10,822,507,416 | 2026-10-18 20:07 | MD5 resmi: `8525733283c2c5f98891a0dca036e7c7` | md5sum -c OK |  |
| `cic-ids2017/Thursday-WorkingHours.pcap` | 8,302,500,180 | 2026-10-18 21:35 | MD5 resmi: `043d37cd08de4e165a5498d0d6564a65` | md5sum -c OK |  |
| `cic-ids2017/Tuesday-WorkingHours.pcap` | 11,048,283,608 | 2026-10-18 20:48 | MD5 resmi: `2d976fec5b8b3676c1c4152a9195bba7` | md5sum -c OK |  |
| `cic-ids2017/Wednesday-workingHours.pcap` | 13,420,789,612 | 2026-10-18 21:18 | MD5 resmi: `a8c9cd0ea22e3df6acc1c5972f38f0bf` | md5sum -c OK |  |

## CSE-CIC-IDS2018 ham PCAP + host logları (3 gün)

- **Kaynak:** https://cse-cic-ids2018.s3.amazonaws.com/Original%20Network%20Traffic%20and%20Log%20data/<gün>/
- **Atıf:** S18
- **Dosya sayısı:** 6

| Dosya | Boyut (bayt) | İndirme (mtime) | Hash | Doğrulama | İçerik |
|---|---|---|---|---|---|
| `cse-cic-ids2018/Friday-02-03-2018/logs.zip` | 236,732,757 | 2018-10-10 12:00 | SHA256 yerel: `2a0a350a48ac127d24689754632dcc9c1471f5362af404b71f986e313fcdb11a` | unzip -t OK | 431 dosya, açılmış toplam 2,453,418,879 bayt |
| `cse-cic-ids2018/Friday-02-03-2018/pcap.zip` | 44,789,835,888 | 2018-10-10 12:00 | SHA256 yerel: `f44cceabb0b018ee824ea8717371d384b53463994bbd7eac4add96f5e768d317` | unzip -t OK | 443 dosya, açılmış toplam 54,805,867,342 bayt |
| `cse-cic-ids2018/Thursday-01-03-2018/logs.zip` | 227,624,294 | 2018-10-10 13:41 | SHA256 yerel: `61534e4423f31aa10f68cb24704e44cdb9355e758be783d553ee65ddfcf74150` | unzip -t OK | 421 dosya, açılmış toplam 2,382,469,478 bayt |
| `cse-cic-ids2018/Thursday-01-03-2018/pcap.zip` | 52,358,069,106 | 2018-10-10 13:41 | SHA256 yerel: `9dea129103cd4027e4e213bfd0915fa04db91608f3fb83934d0bdc22687f8135` | unzip -t OK | 443 dosya, açılmış toplam 63,280,173,042 bayt |
| `cse-cic-ids2018/Wednesday-28-02-2018/logs.zip` | 226,631,826 | 2018-10-10 16:44 | SHA256 yerel: `c929c83536249a569aca413a6c703b646b838111b6c1a4945ded14a8e9b878d1` | unzip -t OK | 434 dosya, açılmış toplam 2,388,608,354 bayt |
| `cse-cic-ids2018/Wednesday-28-02-2018/pcap.zip` | 53,251,694,487 | 2018-10-11 14:21 | SHA256 yerel: `134e6ed3855b7ec0b4552f26c16c3b2d94bd50b384778ab1a4fa6157974b59ca` | unzip -t OK | 437 dosya, açılmış toplam 63,669,689,649 bayt |

## CIC-IDS-2017 orijinal etiketli akışlar (TrafficLabelling)

- **Kaynak:** https://cicresearch.ca/CICDataset/CIC-IDS-2017/ → CSVs/GeneratedLabelledFlows.zip
- **Atıf:** S18
- **Dosya sayısı:** 1

| Dosya | Boyut (bayt) | İndirme (mtime) | Hash | Doğrulama | İçerik |
|---|---|---|---|---|---|
| `labels/cic-original/2017/GeneratedLabelledFlows.zip` | 283,876,488 | 2026-10-24 12:51 | MD5 resmi: `5ca3f8f69e3514950681615824149973`<br>SHA256 yerel: `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a` | unzip -t OK | `TrafficLabelling /Wednesday-workingHours.pcap_ISCX.csv` (285,642,925)<br>`TrafficLabelling /Tuesday-WorkingHours.pcap_ISCX.csv` (174,696,560)<br>`TrafficLabelling /Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` (92,030,223)<br>`TrafficLabelling /Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` (108,723,183)<br>`TrafficLabelling /Monday-WorkingHours.pcap_ISCX.csv` (268,649,908)<br>`TrafficLabelling /Friday-WorkingHours-Morning.pcap_ISCX.csv` (75,386,737)<br>`TrafficLabelling /Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (96,101,069)<br>`TrafficLabelling /Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (101,874,777) |

## CNS2022 düzeltilmiş veri setleri (Distrinet, KU Leuven)

- **Kaynak:** https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/
- **Atıf:** L22, E21
- **Dosya sayısı:** 2

| Dosya | Boyut (bayt) | İndirme (mtime) | Hash | Doğrulama | İçerik |
|---|---|---|---|---|---|
| `labels/cns2022/CICIDS2017_improved.zip` | 343,549,013 | 2026-10-24 12:23 | SHA256 yerel: `97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883` | unzip -t OK | `friday.csv` (285,188,226)<br>`monday.csv` (207,875,155)<br>`thursday.csv` (189,519,159)<br>`tuesday.csv` (178,397,720)<br>`wednesday.csv` (291,290,505) |
| `labels/cns2022/CSECICIDS2018_improved.zip` | 10,426,851,729 | 2026-10-24 12:42 | SHA256 yerel: `7f7b6f8065a88527bcb6e1579f088e1d0480a49903c5fd7e4e907ab238344f6e` | unzip -t OK | `Wednesday-14-02-2018.csv` (3,262,583,806)<br>`Friday-16-02-2018.csv` (4,211,741,805)<br>`Tuesday-20-02-2018.csv` (3,431,246,090)<br>`Wednesday-21-02-2018.csv` (3,952,691,068)<br>`Thursday-22-02-2018.csv` (3,473,832,504)<br>`Friday-23-02-2018.csv` (3,409,376,619)<br>`Wednesday-28-02-2018.csv` (3,812,223,732)<br>`Thursday-01-03-2018.csv` (3,808,397,458)<br>`Thursday-15-02-2018.csv` (2,992,535,617)<br>`Friday-02-03-2018.csv` (3,689,837,784) |

## Atıflar

- **S18:** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *ICISSP 2018*, 108–116. https://doi.org/10.5220/0006639801080116
- **L22:** Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. *IEEE CNS 2022*, 254–262. https://doi.org/10.1109/CNS56114.2022.9947235
- **E21:** Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: The CICIDS2017 case study. *IEEE SPW 2021*, 7–12. https://doi.org/10.1109/SPW53761.2021.00009

## Kullanım koşulları ve kurallar

- Kaynak sayfalarındaki atıf koşullarına uyulur; lisans metinleri **teyit edilecek**.
- `/data/raw` salt okunur kabul edilir; ham PCAP'ler sunucudan dışarı kopyalanmaz.
- İndirme Token'ları ve kimlik bilgileri hiçbir dosyaya yazılmaz.

## Kontrol sonucu

- Sorun bulunmadı.
