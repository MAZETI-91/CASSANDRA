# CASSANDRA M5.6.2: Ingatan tentang Orang Lain & Konfirmasi Hubungan oleh Pemilik

**Tanggal:** 2026-12-13
**Branch:** `feature/qwen35-runtime` (belum di-commit)
**Status:** selesai & diaudit. 547 tes otomatis lulus, dan 156 dari 156 pemeriksaan lulus di aplikasi desktop dengan model produksi. Database produksi `data/cassandra.db` telah termigrasi ke skema v10 dengan cadangan otomatis terverifikasi (`data/backups/cassandra_pre_v10_20261212_201956_720839.db`, `integrity_check` ok, `foreign_key_check` kosong).

M5.6.2 melanjutkan [M5.6](M5_6_SOCIAL_INTELLIGENCE_REPORT.md). Dua hal di laporan M5.6 sudah berubah:

- Orang yang belum setuju diingat, dan orang tanpa nama, dulu tidak meninggalkan catatan sama sekali. Sekarang waktu ngobrol dan topik umumnya dicatat. Isi obrolannya tetap tidak.
- Skema database naik dari v9 ke v10.

## Ringkasan

Saat orang lain mengobrol dengan CASSANDRA, pemilik bisa bertanya sesudahnya siapa yang datang dan apa yang dibicarakan. Jawabannya disusun aplikasi dari catatan di database, bukan ditulis model, jadi tidak bisa mengarang percakapan. Hubungan yang diakui seseorang tetap berstatus pengakuan sampai pemilik memastikannya.

Contoh dari uji dengan aplikasi desktop dan Qwen3.5-4B:

> **Aris:** Tadi kamu ngobrol sama siapa?
>
> **CASSANDRA:** Tadi sekitar pukul 03.10 aku ngobrol dengan seseorang yang memperkenalkan diri sebagai Cinta Dina Puspita dan biasa dipanggil Cici. Menurut pengakuannya, dia Cici yang kamu kenal, temanmu. Dia bilang dia pacarmu, tapi status itu masih menunggu konfirmasi darimu. Topik umumnya kuliah atau sekolah dan makanan. Aku mengenalinya hanya dari nama yang diketik, bukan dari suara atau wajah. Apa benar Cici pacarmu?
>
> **Aris:** Iya, benar. Cici itu pacarku.
>
> **CASSANDRA:** Baik, sekarang sudah dipastikan olehmu: Cici pacarmu.

## 1. Perubahan arsitektur

| Berkas | Peran |
| :--- | :--- |
| `continual_learning/social_memory.py` (baru) | Catatan hubungan: pengakuan, konfirmasi, koreksi, riwayat |
| `core/relationships.py` (baru) | Membaca hubungan dari kalimat, dari sisi tamu maupun pemilik |
| `core/social_recall.py` (baru) | Memilih apa yang dicatat dari kunjungan, lalu menceritakannya ke pemilik |
| `continual_learning/person_registry.py` | Jenis orang (`PersonKind`) dan pencocokan nama (`recognize`) |
| `core/speaker_identity.py` | Pertanyaan "apa benar kamu orang yang sama?", nama panggilan, pemberitahuan sebelum izin |
| `continual_learning/user_profiles.py` | Kunjungan, izin, masa simpan, skema v10 |
| `desktop/speaker_sessions.py` | Menghubungkan semuanya dengan setiap pesan |
| `desktop/ui/people_dialog.py` | Pemilik melihat, memastikan, membetulkan, dan menghapus |
| `continual_learning/memory/memory_extractor.py` | Mengenali "Aku punya teman namanya Cinta, biasanya kupanggil Cici" |

Jenis orang dipisahkan dari jenis hubungan. `DEVICE_OWNER` adalah pemilik, `KNOWN_PERSON` orang yang dikenal, `GUEST` orang yang pernah mengobrol tetapi hubungannya belum dipastikan, dan `UNKNOWN_PERSON` orang tanpa nama.

Yang tidak diubah: model Qwen3.5-4B, `llama-server`, threading CUDA, backend Rust dan cadangan Python, isolasi data antarorang dari M5.5, serta daftar dependency.

## 2. Perubahan database

Skema v10 hanya menambah. Tidak ada kolom atau baris lama yang diubah.

| Yang dicatat | Tempat |
| :--- | :--- |
| A. Identitas orang | `user_profiles`, ditambah `full_name`, `aliases_json`, `consent_state`, `identity_evidence`, `identity_confidence`, `link_evidence`, `distinct_from_json` |
| B. Riwayat hubungan | `relationship_records`, satu-satunya tabel baru |
| C. Riwayat kunjungan | `conversation_sessions`, ditambah `speaker_name`, `identity_state`, `topics_json`, `highlights_json` |
| D. Ingatan tentang obrolan seseorang | Tabel memori yang sudah ada, di ruang milik orang itu |

`relationship_records` diperlukan karena satu orang bisa punya beberapa status sepanjang waktu, masing-masing dengan sumber dan masa berlaku. Tabel lama hanya menyimpan satu hubungan per orang.

**Migrasi.** Dilatih pada salinan database produksi yang sekarang berskema v9: `integrity_check` ok, `foreign_key_check` kosong, tidak ada baris lama yang hilang atau berubah, dan cadangan otomatisnya identik dengan kondisi awal.

**Database produksi telah termigrasi ke v10** saat aplikasi dibuka (`2026-12-12T20:19:56Z`), dengan cadangan otomatis `data/backups/cassandra_pre_v10_20261212_201956_720839.db`, `PRAGMA integrity_check = ok`, dan `PRAGMA foreign_key_check` kosong.

## 3. Mencocokkan identitas

1. Nama yang disebut dibandingkan dengan nama, nama lengkap, dan panggilan semua orang yang dikenal, termasuk orang yang hanya pernah diceritakan pemilik.
2. Kalau ada yang mirip, CASSANDRA bertanya. Hanya jawaban "iya" yang menghubungkan keduanya, dan sumbernya dicatat sebagai pengakuan orang itu sendiri.
3. Pemilik bisa memastikan atau memisahkan keduanya nanti. Pemisahan diingat, jadi pertanyaan yang sama tidak diulang.
4. "Cinta Laura" tidak dianggap Cinta Dina Puspita. Dua orang dengan nama panggilan sama tetap dua orang.
5. Orang yang menyebut nama pendek tidak diberi tahu nama lengkap yang tersimpan.

## 4. Memastikan hubungan

| Status | Artinya |
| :--- | :--- |
| `UNKNOWN` | Belum ada keterangan |
| `SELF_CLAIMED` | Kata orangnya sendiri |
| `OWNER_CONFIRMED` | Dipastikan pemilik |
| `OWNER_CORRECTED` | Dibetulkan pemilik |
| `DISPUTED` | Bertentangan dengan keterangan pemilik |
| `OUTDATED` | Pernah berlaku, sekarang riwayat |

- Pengakuan tidak pernah berubah menjadi `OWNER_CONFIRMED` dengan sendirinya, sekalipun cocok dengan catatan pemilik.
- Ucapan pemilik mengalahkan pengakuan. Status lama ditutup dengan tanggal dan tidak dihapus.
- Membetulkan hubungan tidak mengubah nama atau identitas orangnya.
- Konfirmasi hanya diterima kalau aplikasi dibuka sebagai pemilik atau tombol "Ini Aris" ditekan. Mengetik "ini aku Aris" tidak cukup.

## 5. Menjawab pertanyaan pemilik

Pertanyaan yang dikenali: siapa yang tadi mengobrol, siapa yang memakai CASSANDRA, apa yang dikatakan seseorang, orang baru, dan kabar baru. Waktu seperti "tadi", "kemarin", dan "minggu ini" ikut dibaca.

- Orang tanpa nama dilaporkan sebagai orang yang tidak dikenal.
- Jawaban menyebut bahwa orang dikenali hanya dari nama yang diketik, bukan suara atau wajah.
- Nama yang belum pernah datang dijawab apa adanya. Pada uji langsung pertama, model mengarang cerita untuk pertanyaan seperti ini, jadi sekarang dijawab aplikasi.
- Cerita pribadi (kesehatan, perasaan, uang, percintaan) tidak diceritakan ulang. Pemilik hanya diberi tahu bahwa ada cerita pribadi dan disarankan bertanya langsung.
- "Jangan bilang Aris" membuat pesan itu tidak dicatat. Topik umumnya bisa tetap terlihat kalau pesannya baru dirahasiakan belakangan.

## 6. Apa yang disimpan dan berapa lama

| Lapisan | Isi | Masa simpan |
| :--- | :--- | :--- |
| Konteks obrolan | Pesan yang sedang berjalan | Sampai aplikasi ditutup |
| Catatan kunjungan | Nama yang disebut, waktu, topik umum, pengakuan hubungan | 90 hari untuk orang yang belum setuju, seterusnya untuk yang setuju |
| Ingatan jangka panjang | Isi cerita, maksimal 8 kutipan per kunjungan | Hanya setelah orangnya setuju, sampai dihapus |
| Data sensitif | Alamat, nomor, dan sejenisnya | Aturan lama: terenkripsi DPAPI atau ditolak |

Sebelum meminta izin, CASSANDRA menyebutkan apa yang dicatat kalau orangnya menolak, bahwa catatan ada di komputer ini, dan bahwa pemilik bisa melihat serta menghapusnya. Orang tanpa nama diberi tahu hal yang sama.

Pemilik mengelola semuanya di **Memori > Orang yang dikenal**: mengganti nama, memastikan hubungan, memisahkan orang, menghapus satu catatan, atau melupakan seseorang. Orang yang dihapus pemilik dari daftar kontaknya tidak ikut kehilangan ucapannya sendiri.

## 7. Hasil tes

**Tes otomatis:** 547 lulus, 0 gagal, termasuk semua tes M5.6 (sebelumnya 454) dan 1 regression test audit privasi tambahan.

**Aplikasi desktop dengan Qwen3.5-4B**, lima proses terpisah, database terisolasi:

| Fase | Isi | Hasil |
| :--- | :--- | :---: |
| `friends` | Cici datang, mengaku, Aris bertanya dan memastikan | 25/25 |
| `later` | Setelah restart: koreksi, Cici kembali, Cinta Laura, orang tanpa nama, dialog pemilik | 19/19 |
| `visit` | Skenario M5.6 | 88/88 |
| `crash` | Aplikasi dimatikan paksa di tengah balasan | 7/7 |
| `recovery` | Dibuka lagi setelah dimatikan paksa | 17/17 |

Prompt terpanjang 1536 token dari batas 2048.

Uji ini dijalankan tiga kali. Dua putaran pertama menemukan kesalahan yang tidak tertangkap tes otomatis, semuanya sudah dibetulkan dan diberi tes:

- "Aku punya teman namanya Cinta, biasanya kupanggil Cici" tidak tercatat.
- Jawaban "Cici aja" dan "Cinta Laura aja" untuk pertanyaan nama panggilan terbaca salah.
- Model mengarang cerita tentang orang yang belum pernah datang.
- Cerita Cici tidak muncul lagi saat dia kembali, karena hanya ada di catatan kunjungan. Sekarang kutipan yang relevan ikut diberikan ke model, hanya dalam obrolan dengan Cici sendiri.
- Model membicarakan Cici sebagai orang ketiga saat Cici yang bertanya.

Menjalankan ulang:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_m56_social_identity_desktop.py --out <folder kosong>
```

### Skenario yang diminta

| Skenario | Tes otomatis | Aplikasi dan model asli |
| :--- | :---: | :---: |
| Cinta memperkenalkan diri, dicocokkan dengan Cici, dan ditanya panggilannya | ya | ya |
| Mengaku pacar, tercatat `SELF_CLAIMED` | ya | ya |
| Aris kembali, bertanya, dan mendapat ringkasan yang benar | ya | ya |
| Aris memastikan, lalu membetulkan. Status lama jadi riwayat | ya | ya |
| Orang yang sama kembali di sesi berikutnya | ya | ya |
| Orang bernama mirip tidak digabung | ya | ya |
| Orang tanpa nama dicatat sesuai kebijakan | ya | ya |
| Pembicara dan orang yang dibicarakan tidak tertukar | ya | ya |
| Ingatan pribadi Aris tidak bocor | ya | ya |
| Riwayat bertahan setelah restart | ya | ya |
| Hapus dan koreksi sesuai izin | ya | dialog dibuka, penghapusan lewat tes otomatis |
| Semua tes M5.6 tetap lulus | ya | ya |

## 8. Bukti setelah restart

Fase `friends` dan `later` adalah dua proses aplikasi yang berbeda dengan database yang sama. Setelah aplikasi ditutup dan dibuka lagi:

- "Siapa yang terakhir ngobrol sama kamu?" dijawab dengan Cici, hubungannya, waktu, dan topiknya.
- Setelah Aris membetulkan hubungan, daftar pemilik menampilkan tiga catatan: teman (berlaku), pacar (tidak berlaku sejak dibetulkan), dan teman (catatan awal).
- Cici kembali dan bertanya "Kamu ingat aku lagi belajar masak apa?". Jawabannya: "Aku ingat kamu lagi belajar masak rendang buat acara kampus."
- Cinta Laura menanyakan hal yang sama dan tidak mendapat apa pun dari cerita Cici.
- `integrity_check` ok dan `foreign_key_check` kosong, termasuk setelah aplikasi dimatikan paksa.

## 9. Keamanan dan izin

- **Dikenali bukan berarti diberi akses.** Cici yang sudah dipastikan sebagai pacar Aris tetap tidak bisa membaca ingatan Aris.
- Pertanyaan "siapa yang tadi ngobrol" dan "tadi Budi bilang apa" dari orang lain ditolak. Jawabannya hanya untuk pemilik.
- Bacaan daftar kunjungan dan perubahan hubungan diperiksa lagi di lapisan data, bukan hanya di tampilan.
- Tidak ada data yang dikirim ke layanan luar, dan tidak ada audio atau video yang direkam.
- Data uji memakai database terpisah. `data/cassandra.db` tidak disentuh selama pengerjaan ini.

## 10. Batasan yang tersisa

1. **Nama yang diketik bukan bukti.** Siapa pun bisa mengaku sebagai Cici. CASSANDRA menyebutkannya setiap kali bercerita, tetapi tidak bisa memeriksanya.
2. **Aplikasi terbuka sebagai pemilik.** Orang yang membuka laptop saat tidak terkunci dianggap Aris. Pemeriksaan lewat kata sandi atau PIN Windows belum dibuat.
3. **Pengenal kalimat memakai pola.** Kalimat yang sangat tidak biasa bisa terlewat dan dijawab model. Untuk pertanyaan tentang kunjungan, jawaban seperti itu bisa saja salah.
4. **Pengunjung belum bisa menghapus catatan kunjungannya sendiri.** Pemilik yang melakukannya.
5. **Database tidak terenkripsi seluruhnya.** Hanya data sensitif yang dilindungi DPAPI.
6. **Model kadang mencampur bahasa.** Bahasa Sunda keluar campur dengan bahasa Indonesia.

## Status per bagian

**Dibuat dan diuji dengan aplikasi desktop dan model asli**
Pengenalan orang, pencocokan dengan konfirmasi, nama panggilan, pengakuan hubungan, konfirmasi dan koreksi pemilik, cerita ke pemilik, catatan orang tanpa nama, pesan yang dirahasiakan, dan riwayat setelah restart.

**Dibuat, diuji sebagian**
Masa simpan 90 hari (diuji dengan tanggal buatan) dan tombol hapus di dialog (tes otomatis, belum diklik bersama model asli). Migrasi v10 telah terverifikasi pada salinan maupun `data/cassandra.db` produksi.

**Baru disiapkan antarmukanya**
Pengenalan lewat suara, kamera, dan layar. Tidak ada mikrofon atau kamera yang diakses.

**Belum dibuat**
Pengenalan suara, pengenalan wajah, dan pemeriksaan identitas lewat Windows.
