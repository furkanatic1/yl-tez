#!/usr/bin/env python3
"""/data/raw altındaki ham veri ve etiket dosyalarından DATA_MANIFEST.md üretir.

Hash HESAPLAMAZ: mevcut hash dosyalarını (*.md5, SHA256SUMS*/MD5SUMS*, integrity_*.log) okur ve
dosyalarla eşleştirir; doğrulama sonuçlarını (md5sum -c "OK", "ZIP OK") integrity log'larından alır.
Sadece Python standart kütüphanesi kullanır.

Kullanım: python3 -I scripts/make_manifest.py [çıktı.md]   (varsayılan: <proje>/docs/DATA_MANIFEST.md)
"""
import datetime as dt
import os
import pathlib
import re
import shutil
import sys
import zipfile

RAW = pathlib.Path(os.environ.get("YL_RAW", "/data/raw"))
OUT = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1
       else pathlib.Path(__file__).resolve().parents[1] / "docs" / "DATA_MANIFEST.md")
HASH_RE = re.compile(r"^([0-9a-fA-F]{64}|[0-9a-fA-F]{32})\s+\*?(\S.*?)\s*$")
SOURCES = [  # (glob, başlık, kaynak, atıf)
    ("cic-ids2017/*.pcap", "CIC-IDS-2017 ham PCAP (gerçek biçim pcapng)",
     "https://cicresearch.ca/CICDataset/CIC-IDS-2017/ → PCAPs/ (UNB; form + Token çerezi)", "S18"),
    ("cse-cic-ids2018/*/*.zip", "CSE-CIC-IDS2018 ham PCAP + host logları (3 gün)",
     "https://cse-cic-ids2018.s3.amazonaws.com/Original%20Network%20Traffic%20and%20Log%20data/<gün>/", "S18"),
    ("labels/cic-original/2017/*.zip", "CIC-IDS-2017 orijinal etiketli akışlar (TrafficLabelling)",
     "https://cicresearch.ca/CICDataset/CIC-IDS-2017/ → CSVs/GeneratedLabelledFlows.zip", "S18"),
    ("labels/cns2022/*.zip", "CNS2022 düzeltilmiş veri setleri (Distrinet, KU Leuven)",
     "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/", "L22, E21"),
]
CITES = {
    "S18": "Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion "
           "detection dataset and intrusion traffic characterization. *ICISSP 2018*, 108–116. "
           "https://doi.org/10.5220/0006639801080116",
    "L22": "Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: "
           "A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. *IEEE CNS 2022*, 254–262. "
           "https://doi.org/10.1109/CNS56114.2022.9947235",
    "E21": "Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: "
           "The CICIDS2017 case study. *IEEE SPW 2021*, 7–12. https://doi.org/10.1109/SPW53761.2021.00009",
}


def hum(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or u == "TB":
            return f"{n:,.1f} {u}" if u != "B" else f"{n} B"
        n /= 1000


def collect():
    entries = []  # (algo, hash, rel, hashfile, official)
    files = sorted(set(RAW.rglob("*.md5")) | set(RAW.rglob("SHA256SUMS*")) | set(RAW.rglob("MD5SUMS*"))
                   | set(RAW.glob("integrity_*.log")))
    for f in files:
        official = f.suffix == ".md5"  # UNB'nin yayımladığı .md5 dosyaları
        for line in f.read_text(errors="replace").splitlines():
            m = HASH_RE.match(line)
            if m:
                h = m.group(1).lower()
                entries.append(("MD5" if len(h) == 32 else "SHA256", h, m.group(2).lstrip("./"), f, official))
    md5ok, zipok = set(), set()
    for f in RAW.glob("integrity_*.log"):
        for line in f.read_text(errors="replace").splitlines():
            if m := re.match(r"^(.+?): OK$", line):
                md5ok.add(pathlib.PurePath(m.group(1)).name)
            if m := re.match(r"^ZIP OK\s+(\S+)$", line):
                zipok.add(m.group(1))
    return entries, md5ok, zipok


def hashes_for(path, entries):
    found = {}
    for algo, h, rel, hf, off in entries:
        strong = (hf.parent / rel).resolve() == path.resolve()
        weak = "/" in rel and str(path).endswith("/" + rel)
        if strong or weak:
            d = found.setdefault((algo, h), dict(official=False, src=set()))
            d["official"] |= off
            d["src"].add(hf.name)
    return found


def main():
    entries, md5ok, zipok = collect()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    du = shutil.disk_usage("/data" if pathlib.Path("/data").exists() else RAW)
    L = [f"# Veri manifestosu (DATA_MANIFEST)\n",
         f"> Üretim: {now} · `scripts/make_manifest.py` · Kaynak dizin: `{RAW}`  ",
         f"> Disk (/data): {hum(du.used)} / {hum(du.total)} kullanılıyor (%{100 * du.used / du.total:.0f})\n",
         "Hash'ler bu betikte hesaplanmaz; indirme sonrası üretilen hash dosyalarından ve bütünlük "
         "log'larından okunur. **Resmi** = veri sağlayıcının yayımladığı hash; **yerel** = indirme "
         "sonrası bizim ürettiğimiz hash (sağlayıcı checksum yayımlamıyor). İndirme tarihi = dosya mtime (UTC).\n"]
    problems = []
    for pattern, title, src, cite in SOURCES:
        files = sorted(RAW.glob(pattern))
        L += [f"## {title}\n", f"- **Kaynak:** {src}", f"- **Atıf:** {cite}", f"- **Dosya sayısı:** {len(files)}\n",
              "| Dosya | Boyut (bayt) | İndirme (mtime) | Hash | Doğrulama | İçerik |", "|---|---|---|---|---|---|"]
        for p in files:
            st = p.stat()
            hs = hashes_for(p, entries)
            by_algo = {}
            for (algo, h), d in hs.items():
                by_algo.setdefault(algo, []).append((h, d))
            hcells = []
            for algo, lst in sorted(by_algo.items()):
                if len(lst) > 1:
                    problems.append(f"ÇELİŞKİ {p}: {algo} için {len(lst)} farklı değer")
                for h, d in lst:
                    hcells.append(f"{algo} {'resmi' if d['official'] else 'yerel'}: `{h}`")
            if not hcells:
                problems.append(f"HASH YOK {p}")
            ver = []
            if p.name in md5ok:
                ver.append("md5sum -c OK")
            if str(p) in zipok:
                ver.append("unzip -t OK")
            content = ""
            if p.suffix == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        inf = [i for i in z.infolist() if not i.is_dir()]
                        tot = sum(i.file_size for i in inf)
                        if len(inf) <= 12:
                            content = "<br>".join(f"`{i.filename}` ({i.file_size:,})" for i in inf)
                        else:
                            content = f"{len(inf)} dosya, açılmış toplam {tot:,} bayt"
                except zipfile.BadZipFile:
                    content = "**BOZUK ZIP**"
                    problems.append(f"BOZUK ZIP {p}")
            mt = dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
            L.append(f"| `{p.relative_to(RAW)}` | {st.st_size:,} | {mt} | {'<br>'.join(hcells) or '—'} | "
                     f"{', '.join(ver) or '—'} | {content} |")
        L.append("")
    L += ["## Atıflar\n"] + [f"- **{k}:** {v}" for k, v in CITES.items()]
    L += ["", "## Kullanım koşulları ve kurallar\n",
          "- Kaynak sayfalarındaki atıf koşullarına uyulur; lisans metinleri **teyit edilecek**.",
          "- `/data/raw` salt okunur kabul edilir; ham PCAP'ler sunucudan dışarı kopyalanmaz.",
          "- İndirme Token'ları ve kimlik bilgileri hiçbir dosyaya yazılmaz.", ""]
    L += ["## Kontrol sonucu\n"] + ([f"- {x}" for x in problems] if problems else ["- Sorun bulunmadı."])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Yazıldı: {OUT}")
    print("\n".join(problems) if problems else "Kontrol: sorun bulunmadı.")


if __name__ == "__main__":
    main()
