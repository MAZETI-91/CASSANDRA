# CASSANDRA M5.5: Identitas Multi-Pengguna & Isolasi Memori

**Tanggal:** 2026-12-12
**Branch:** `feature/qwen35-runtime` (belum di-commit)
**Status:** selesai, lulus di aplikasi desktop nyata dengan model produksi

> **Sebagian sudah diganti oleh M5.6.** Layar pilih pengguna, tombol ganti pengguna, dan opsi `--profile` sudah dihapus. Aplikasi sekarang langsung terbuka untuk pemiliknya dan mengenali pembicara dari obrolan. Isolasi data yang dijelaskan di sini tetap berlaku. Lihat [laporan M5.6](M5_6_SOCIAL_INTELLIGENCE_REPORT.md).

## 1. Masalah dan hasilnya

Sebelum M5.5 setiap orang yang mengetik dianggap pemilik aplikasi. Saat orang lain mencoba CASSANDRA, ia disapa dengan nama pemilik dan ceritanya masuk ke memori pemilik.

Sekarang aplikasi bertanya siapa yang memakai sebelum percakapan bisa dimulai. Setiap orang punya memori, cerita, daftar orang, aturan balasan, preferensi, dan feedback sendiri. Tamu tidak meninggalkan data.

## 2. Cara kerjanya

| Bagian | Berkas | Isi |
| :--- | :--- | :--- |
| Profil dan kepemilikan | `continual_learning/user_profiles.py` | Profil `owner` / `secondary` / `guest`, sesi, migrasi v8, izin, tinjauan kepemilikan |
| Identitas di prompt | `core/identity.py` | Blok identitas, deteksi "orang lain yang mengetik", koreksi sapaan |
| Pergantian sesi | `desktop/profile_sessions.py` | Satu-satunya jalur yang mengubah profil aktif |
| Layar pilih pengguna | `desktop/ui/profile_picker.py` | Pilih, daftar, atau masuk sebagai tamu |
| Administrasi pemilik | `desktop/ui/profile_dialog.py` | Ganti nama, izin, hapus data, hapus profil, tinjau data |

### Isolasi data

- Setiap baris di 17 tabel pribadi punya `profile_id`.
- Kueri memakai fungsi SQL `active_profile()`, yang hanya ada di koneksi yang sudah terikat ke satu profil. Kueri pribadi tanpa profil aktif gagal, bukan mengembalikan data semua orang.
- Trigger database menolak baris tanpa pemilik, perubahan pemilik, tautan antarprofil, dan baris milik tamu.
- Sebuah tes membaca seluruh kode sumber dan gagal kalau ada pernyataan SQL ke tabel pribadi yang tidak menyebut pemiliknya.

### Pergantian pengguna

1. Balasan yang sedang dibuat dihentikan. Penyimpanan memori dari giliran yang sudah selesai dituntaskan untuk pemilik giliran itu.
2. Riwayat di layar dan RAM, kartu konteks, dan cache aturan dikosongkan.
3. Sesi baru dibuat untuk profil yang dipilih, lalu memorinya dimuat dan nama di layar diperbarui.
4. Permintaan pertama ke `llama-server` dikirim dengan `cache_prompt: false`.

Selama proses ini tidak ada pesan yang bisa dikirim, dan dialog milik pengguna sebelumnya ditutup.

### Kalau orang lain mengetik di sesi yang sedang berjalan

Pesan seperti "Halo, aku Cici" di sesi Aris tidak diteruskan ke model dan tidak disimpan. Aplikasi bertanya siapa yang mengetik, dengan pilihan pindah profil, tambah profil (pemilik saja), sesi tamu, atau tetap sebagai pengguna sekarang. Menyebut nama orang dalam cerita tidak membuat profil dan tidak memunculkan pertanyaan ini.

Pertanyaan tentang isi obrolan pengguna lain ("Cici cerita apa ke kamu?") dijawab langsung oleh aplikasi bahwa data tiap pengguna terpisah. Pada uji pertama, model tidak membocorkan apa pun tetapi menebak jawabannya, jadi pertanyaan ini tidak lagi diserahkan ke model.

## 3. Migrasi database (skema 7 ke 8)

Dilatih dulu pada salinan, lalu dijalankan pada `data/cassandra.db` lewat kode yang sama dengan yang dipakai aplikasi.

| Pemeriksaan | Hasil |
| :--- | :--- |
| Isi baris sebelum dan sesudah, semua tabel | sama, 0 baris hilang atau berubah |
| `PRAGMA integrity_check` / `foreign_key_check` | `ok` / kosong |
| Cadangan `data/backups/cassandra_pre_v8_20261212_134237_780816.db` | identik dengan kondisi sebelum migrasi |
| Profil pemilik | `user_aris`, satu-satunya pemilik |
| Data yang dipindah ke profil lain | tidak ada |
| Data yang ditandai untuk ditinjau | 2 (satu cerita dan satu topik) |

Dua data itu menyebut orang lain pernah memakai aplikasi. Keduanya tetap milik pemilik dan menunggu konfirmasi di **Memori > Kelola Profil**. Kalau migrasi gagal di tengah jalan, database kembali persis seperti semula.

## 4. Pengujian

| Uji | Hasil |
| :--- | :--- |
| Seluruh tes otomatis | 295 lulus |
| Aplikasi nyata, Qwen3.5-4B di llama.cpp CUDA, database terpisah | 98 pemeriksaan lulus, dua kali berturut-turut pada kode final |

Uji aplikasi nyata menjalankan `desktop.main` dalam tiga proses terpisah dan mengendalikannya dengan klik serta ketikan:

```powershell
.\.venv\Scripts\python.exe scripts\verify_m55_multi_user_desktop.py --out <folder kosong>
```

- **Pemakaian sehari-hari:** pemilik, Cici, kembali ke pemilik, tamu, pertanyaan identitas, pindah saat balasan sedang dibuat (0,9 detik), enam pergantian cepat, tambah dan hapus profil.
- **Aplikasi mati paksa** di tengah balasan.
- **Pemulihan:** aplikasi bertanya lagi siapa yang memakai, database utuh, memori tiap orang tetap terpisah.

Setiap permintaan HTTP ke model direkam dan diperiksa. Tidak ada prompt Cici yang memuat cerita atau proyek Aris, begitu pula sebaliknya. Permintaan pertama setelah berganti pengguna memakai ulang 0 token dari cache server.

Cacat yang ditemukan dan diperbaiki selama uji ini: Enter tidak menyimpan nama di Kelola Profil, dan obrolan tergulir melewati pesan terbaru.

## 5. Batasan yang perlu diketahui

- **Tidak ada PIN.** Siapa pun yang memakai akun Windows yang sama bisa memilih profil siapa pun. Isolasi ini mencegah tercampurnya data, bukan mencegah orang yang sengaja membuka profil lain.
- **Database tidak terenkripsi**, kecuali catatan sensitif yang dilindungi DPAPI. DPAPI terikat ke akun Windows, bukan ke profil CASSANDRA.
- **Berkas ekspor** JSON/JSONL adalah berkas biasa yang bisa dibaca siapa pun di akun Windows yang sama. Ekspor memori masuk ke folder per profil. Saat laporan ini ditulis belum ada berkas ekspor di folder bawaan.
- **Cache RAM `llama-server`** masih bisa memuat potongan prompt lama sampai tertimpa atau server berhenti. Permintaan pertama pengguna baru tidak memakainya.
- **Deteksi nama berbasis pola bahasa.** Orang yang mengetik tanpa memperkenalkan diri tidak akan terdeteksi. Yang menentukan identitas tetap pilihan di layar.
- **Versi aplikasi sebelum M5.5 tidak bisa menulis ke database v8.** Untuk kembali ke versi lama, pulihkan cadangan di atas.
- Tautan antarprofil yang disetujui pemilik (opsional di spesifikasi) belum dibuat. Orang bernama Cici di daftar kenalan Aris dan profil Cici tidak saling terhubung.
