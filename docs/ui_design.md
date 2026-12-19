# Desain UI — CAD-Ortopedi (stasiun baca pembaca kedua)

## Subjek dan tugas halaman
Stasiun baca radiograf untuk **pembaca kedua** (riset/pendidikan). Satu tugas: membandingkan
pembacaan mandiri klinisi dengan temuan model, tanpa membuat model tampak lebih pasti dari buktinya.

## Rujukan sistem desain kesehatan
- **NHS digital service manual**: callout informasi dengan garis kiri biru, callout peringatan
  kuning/amber dengan judul eksplisit, bahasa polos, *sentence case*.
- **Konvensi PACS/DICOM viewer**: area baca gelap ("reading room"), anotasi teks di empat sudut
  viewport (identitas citra, model, layer, status).
- **Pelabelan perangkat medis (intended use)**: tujuan penggunaan selalu tampak, bukan di halaman lain.

## Token
| Peran | Nilai |
|---|---|
| Latar | `#F4F6F8` (abu dingin klinis) |
| Permukaan | `#FFFFFF`, garis `#D4DAE0` |
| Tinta / redup | `#14212B` / `#56636F` |
| Viewport | `#0A0D10`, teks sudut `#C9D1D9` |
| Temuan | amber `#FFB000` (terang di atas grayscale; bukan merah yang terbaca "diagnosis") |
| Info / aksi primer | `#1D5C96` |
| Peringatan | `#9A5B00` di atas `#FFF6E5` |
| Huruf | IBM Plex Sans (UI), Plex Sans Condensed (judul), Plex Mono (skor, hash, anotasi sudut) |

## Keputusan yang terkait hazard
| Keputusan | Hazard |
|---|---|
| Tidak ada slider ambang; ambang berasal dari `runs/deployment.json` dan asal-usulnya ditampilkan | H2 |
| Kandidat di bawah ambang hanya tampil bila diaktifkan, kotak putus-putus, panel bertanda "tidak divalidasi" | H2 |
| Region anatomi wajib dipilih; region di luar cakupan memunculkan peringatan sebelum hasil | H5 |
| Heatmap = layer opsional dengan keterangan "bukan lokasi fraktur"; colormap *inferno*, diboboti peta agar citra asli tetap terbaca | H3 |
| Panel "Asal model": SHA-256, ambang, sumber ambang, metrik uji + CI, atau "belum dievaluasi" | H4, H1 |
| "Tidak ada temuan" selalu disertai "bukan bukti tidak ada fraktur" + sensitivitas model | H1 |
| Citra hanya diproses di memori; tidak ada file sementara | H7 |

## Elemen khas
Anotasi empat sudut ala PACS dan tag temuan **T1, T2, …** yang sama di citra dan di daftar temuan,
sehingga pembaca dapat mencocokkan lokasi dan skor tanpa menebak.

## Audit
Diaudit terhadap Web Interface Guidelines (Vercel): dimensi `<img>`, `aria-live` pada panel temuan,
`role="status"` pada peringatan, hierarki heading, `tabular-nums` untuk angka, placeholder "…".
Aturan *Title Case* tidak diterapkan karena antarmuka berbahasa Indonesia (*sentence case*).
