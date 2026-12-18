# Panduan Uji Coba Langsung Gemma 4 E4B di CASSANDRA Desktop

**Untuk:** Aris (Project Owner)  
**Branch:** `feature/qwen35-runtime`  
**Model Default Produksi (Tetap Aktif):** `Qwen3.5-4B — Production` (`qwen35-4b-q4-k-m`)  
**Model Eksperimental Opsional:**
- `Gemma 4 E4B — Experimental / Text` (`gemma4-e4b-q4-k-m-text`)
- `Gemma 4 E4B — Experimental / Vision` (`gemma4-e4b-q4-k-m-vision`)

> [!IMPORTANT]
> Anda **tidak perlu** mengedit file konfigurasi JSON ataupun mengetik perintah terminal untuk berpindah model. Seluruh pemilihan model, perlindungan RAM/VRAM, dan pemulihan otomatis dilakukan langsung dari antarmuka desktop CASSANDRA.

---

## 1. Tiga Profil Model yang Tersedia di Aplikasi

| Profil di Dropdown | Kategori | Input Gambar (Vision) | Input Audio | Ambang Preflight RAM / VRAM | Catatan Penggunaan |
|---|---|---:|---:|---|---|
| **Qwen3.5-4B — Production** | Produksi (Default) | **Aktif (`Vision: ON`)** | Tidak aktif | `>= 512 MiB` RAM · `>= 1,600 MiB` VRAM | Selalu menjadi default setiap kali CASSANDRA dibuka ulang. Paling ringan dan stabil untuk RAM 12 GB. |
| **Gemma 4 E4B — Experimental / Text** | Eksperimental | **Nonaktif (`Vision: OFF`)** | Tidak aktif | `>= 3,800 MiB` RAM *(provisional)* · `>= 3,200 MiB` VRAM | Paling cocok untuk mencoba percakapan, memori personal, Hybrid RAG, dan Exa Search pada Gemma 4 dengan konsumsi VRAM paling rendah (`~3,16 GiB`). |
| **Gemma 4 E4B — Experimental / Vision** | Eksperimental | **Aktif (`Vision: ON`)** | Tidak aktif | `>= 4,500 MiB` RAM *(provisional)* · `>= 4,400 MiB` VRAM | Diperlukan bila ingin menguji analisis gambar, tangkapan layar, OCR struk, atau grafik pada Gemma 4. Membutuhkan RAM bebas lebih lega karena memuat `mmproj-F16` (`944 MiB`). |

> [!NOTE]
> Meskipun file proyektor multimodal `mmproj-F16.gguf` milik Gemma 4 membawa encoder audio eksperimental di level runtime, **fitur input audio/suara sengaja dinonaktifkan** pada milestone ini dan belum tersedia di UI.

---

## 2. Cara Membuka Pemilih Model di UI Desktop

Ada **tiga cara mudah** untuk membuka jendela **Model Monitoring & Model Switcher** (khusus sesi pemilik perangkat / Aris):

1. **Tombol cepat `Model`** di pojok kanan **status bar** jendela chat CASSANDRA (tepat di samping indikator `Vision: ON/OFF`).
2. **Tombol `Monitoring`** pada bilah bawah (**footer**) jendela chat CASSANDRA.
3. **Klik kanan ikon CASSANDRA di Windows System Tray** → pilih **`Model Monitoring`**.

---

## 3. Cara Berpindah Model Secara Aman

### A. Beralih ke Gemma 4 E4B (Text Mode)
1. Buka jendela **Model Monitoring & Model Switcher**.
2. Pada kartu **Model Aktif & Runtime Lokal (Single-Model VRAM Guard)**, pilih **`Gemma 4 E4B — Experimental / Text`** pada menu dropdown.
3. Periksa baris informasi preflight di bawah dropdown (menampilkan RAM bebas aktual vs ambang `3800 MiB (provisional)` serta keterangan `Vision TIDAK AKTIF`).
4. Klik tombol **`Ganti & Muat Model`**.
5. CASSANDRA akan **otomatis menghentikan server Qwen terlebih dahulu**, memastikan VRAM kembali `0 MiB`, memeriksa RAM/VRAM bebas, lalu memuat server Gemma Text (`~8–12 detik`).
6. Pastikan badge status di atas chat berubah menjadi:
   `GEMMA 4 E4B | EXPERIMENTAL | TEXT MODE | ONLINE`  
   dan pill indikator menampilkan **`Vision: OFF`** (tombol `+Img` otomatis dinonaktifkan agar gambar tidak diam-diam diabaikan).

### B. Beralih ke Gemma 4 E4B (Vision Mode)
1. Buka **Model Monitoring & Model Switcher**.
2. Pilih **`Gemma 4 E4B — Experimental / Vision`** pada dropdown.
3. Pastikan baris preflight menunjukkan **`SIAP`** (RAM bebas `>= 4,500 MiB` setelah model aktif dilepas).
4. Klik **`Ganti & Muat Model`**.
5. Tunggu hingga badge status di chat berubah menjadi:
   `GEMMA 4 E4B | EXPERIMENTAL | VISION MODE | ONLINE`  
   dan pill indikator menampilkan **`Vision: ON`** (tombol `+Img` aktif kembali).

### C. Kembali ke Qwen3.5-4B (Production Default)
1. Buka **Model Monitoring & Model Switcher**.
2. Pilih **`Qwen3.5-4B — Production`** pada dropdown.
3. Klik **`Ganti & Muat Model`** (`~7 detik`).
4. Pastikan badge kembali menjadi:
   `QWEN3.5-4B | PRODUCTION | VISION | ONLINE`

### D. Perilaku Saat Aplikasi Ditutup & Dibuka Ulang
- Secara bawaan (**kotak centang tidak dicentang**), perubahan ke Gemma hanya berlaku untuk **sesi saat ini**. Jika aplikasi ditutup dan dibuka kembali, CASSANDRA otomatis kembali ke **`Qwen3.5-4B — Production`**.
- Jika Anda secara sadar ingin aplikasi mengingat pilihan model eksperimental di peluncuran berikutnya, centang opsi **`Ingat pilihan model eksperimental saat aplikasi dibuka ulang`** di jendela Model Switcher. Menghapus centang akan langsung mengembalikan startup ke Qwen Production.

---

## 4. Cara Membaca Status RAM, VRAM & Peringatan Preflight

Di jendela **Model Monitoring & Model Switcher** serta panel chat:

- **Status Badge Utama:** Selalu menunjukkan model, tingkat stabilitas (`PRODUCTION` / `EXPERIMENTAL`), mode (`TEXT MODE` / `VISION MODE`), dan status proses (`ONLINE` / `OFFLINE`).
- **Banner Kuning (Notice Banner) di Chat:** Muncul saat profil eksperimental aktif atau ketika RAM bebas saat berjalan turun di bawah `650 MiB` (atau VRAM bebas di bawah `500 MiB`).
- **Kartu Metrik `GPU VRAM` & `RAM Sistem Tersedia`:** Menampilkan pengukuran langsung dari `nvidia-smi` dan Windows `psutil` (klik **`Muat Ulang`** untuk memperbarui kapan saja).
- **Jika Gemma Diblokir oleh Preflight (RAM/VRAM Tidak Cukup):**
  - CASSANDRA **tidak akan memaksa meluncurkan Gemma** dan **tidak akan membiarkan aplikasi crash**.
  - Pesan alasan yang jelas akan muncul (misalnya: `RAM bebas saat ini 4459 MiB, di bawah ambang minimum ... sebesar 4500 MiB (provisional)`), dan CASSANDRA akan **otomatis memulihkan `Qwen3.5-4B — Production`** agar chat tetap bisa dipakai.
  - **Langkah yang bisa dilakukan:**
    1. Tutup sementara tab browser berat, IDE tambahan, atau aplikasi GPU lain.
    2. Jika hanya ingin mencoba chat / RAG / Exa, gunakan profil **`Gemma 4 E4B — Experimental / Text`** (kebutuhan RAM lebih ringan daripada Vision).
    3. Anda juga dapat menekan **`Lepas Model (Bebaskan VRAM)`** terlebih dahulu, menunggu 2–3 detik, lalu klik **`Muat Ulang`** untuk melihat RAM bebas aktual sebelum mencoba memuat Gemma Vision.
    4. Atau tetap gunakan **`Qwen3.5-4B — Production`** yang selalu aman di RAM 12 GB.

---

## 5. Checklist Uji Penerimaan Manual (Owner UAT — Belum Dikerjakan)

> [!NOTE]
> Seluruh item di bawah ini sengaja dibiarkan **belum tercentang (`[ ]`)** karena hanya dapat dinyatakan selesai setelah diuji langsung oleh **Aris** di aplikasi desktop CASSANDRA.

- [ ] **1. Peluncuran Default:** Buka CASSANDRA seperti biasa → pastikan default aktif adalah `QWEN3.5-4B | PRODUCTION | VISION | ONLINE` tanpa error.
- [ ] **2. Beralih ke Gemma Text dari UI:** Buka Model Switcher → pilih `Gemma 4 E4B — Experimental / Text` → klik `Ganti & Muat Model` → pastikan status berubah ke `GEMMA 4 E4B | EXPERIMENTAL | TEXT MODE | ONLINE`, `Vision: OFF`, tombol `+Img` nonaktif, dan VRAM turun ke `~3.16 GiB`.
- [ ] **3. Percakapan Bahasa Indonesia Natural:** Lakukan percakapan santai dan lanjutkan 2–3 giliran → evaluasi apakah nada terasa hangat, natural, tidak berlebihan/menggurui, dan mengikuti panjang respons adaptif (ACI).
- [ ] **4. Recall Memori Personal (Owner & Orang):** Tanyakan fakta tentang diri sendiri (misalnya kampus/magang) dan fakta tentang Cici → pastikan akurat, tidak tercampur antar subjek, dan tidak mengklaim interaksi langsung yang tidak pernah terjadi.
- [ ] **5. Penyimpanan & Pembaruan Memori:** Sampaikan informasi baru (atau uji penyimpanan memori eksplisit) → verifikasi memori tersimpan dengan benar di jendela **Memori** dan tidak merusak catatan lama.
- [ ] **6. Pencarian Pengetahuan Lokal (Hybrid RAG):** Ajukan pertanyaan yang merujuk ke dokumen di folder `data/knowledge/` → verifikasi jawaban akurat disertai sumber lokal, dan aplikasi tetap stabil saat `EmbeddingGemma-300M` berjalan berdampingan dengan Gemma Text.
- [ ] **7. Pencarian Web Eksternal (Exa Search):** Ajukan pertanyaan pengetahuan umum terkini (dengan External Search aktif) → verifikasi hasil menampilkan sumber web Exa, tidak membocorkan data pribadi, dan tidak menimpa memori personal.
- [ ] **8. Beralih ke Gemma Vision & Uji Gambar:** Beralih ke `Gemma 4 E4B — Experimental / Vision` → lampirkan foto/tangkapan layar/struk/grafik lewat `+Img` → verifikasi model memahami isi gambar dengan benar (atau, bila RAM bebas `< 4,500 MiB`, verifikasi preflight memblokir secara aman dengan pesan yang jelas dan memulihkan Qwen).
- [ ] **9. Kembali ke Qwen3.5-4B Production:** Beralih kembali ke `Qwen3.5-4B — Production` → pastikan proses Gemma berhenti bersih, VRAM pulih lalu memuat Qwen kembali, dan chat Qwen berjalan normal.
- [ ] **10. Penutupan Aplikasi & Restart Bersih:** Tutup CASSANDRA (tanpa mencentang opsi "Ingat pilihan model"), pastikan tidak ada proses `llama-server.exe` tersisa, lalu buka ulang → pastikan CASSANDRA kembali ke `Qwen3.5-4B — Production` dan seluruh data di `cassandra.db` tetap utuh.

---

## 6. Cara Memberikan Keputusan Setelah Uji Coba

Setelah mencoba checklist di atas, catat kesan Anda secara langsung mengenai:
1. Kenyamanan percakapan Bahasa Indonesia (Gemma 4 E4B vs Qwen3.5-4B).
2. Responsivitas dan stabilitas di pemakaian harian laptop 12 GB RAM (saat browser/aplikasi lain juga terbuka).
3. Kualitas recall memori personal, RAG lokal, Exa, dan Vision.
4. Apakah Gemma 4 E4B cukup layak dipertahankan sebagai profil eksperimental, dipromosikan, atau tetap menjadikan Qwen3.5-4B sebagai satu-satunya model produksi.
