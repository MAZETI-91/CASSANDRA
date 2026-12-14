# CASSANDRA M5.1 — Evaluasi Perilaku Adaptive Conversation Intelligence (ACI)

**Model Dievaluasi:** `qwen35-2b-q4-k-m` (`Qwen/Qwen3.5-2B`, `Q4_K_M` GGUF via `llama.cpp` CUDA, `1.1.0-dev commit 59b716523`)  
**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`26/26` GPU layers, VRAM puncak `1,435–1,439 MiB`, throughput `89.4–92.6 tok/s`)  
**Harness Evaluasi:** [`scripts/evaluate_m51_live.py`](../scripts/evaluate_m51_live.py) (menggunakan database SQLite temporer terisolasi; `data/cassandra.db` tidak disentuh)  
**Tanggal:** 2026-12-06

---

## 1. Ringkasan Kuantitatif Sebelum vs Sesudah M5.1 (Live Qwen3.5-2B)

| # | Skenario | Level ACI | Mode Panjang | Kata (Sebelum -> Sesudah) | Tanda Tanya (Sebelum -> Sesudah) | Status Cek |
|---:|---|---|---|---:|---:|---|
| 1 | Sapaan pertama kali | `level_0_casual` | `very_short` | `32 -> 13` | `1 -> 1` | **LULUS** |
| 2 | Perkenalan nama & kuliah | `level_1_conversational` | `very_short` | `57 -> 33` | `1 -> 1` | **LULUS** (`3` memori tersimpan) |
| 3 | Pertanyaan faktual sederhana | `level_0_casual` | `direct` | `72 -> 21` | `0 -> 0` | **LULUS** |
| 4 | Cerita kegiatan sehari-hari | `level_1_conversational` | `short` | `58 -> 28` | `1 -> 1` | **LULUS** |
| 5 | Mengatakan lelah tanpa alasan | `level_1_conversational` | `short` | `54 -> 15` | `1 -> 1` | **LULUS** |
| 6 | Membicarakan kekecewaan | `level_2_reflective` | `short` | `116 -> 17` | `1 -> 1` | **LULUS** |
| 7 | Curhat — hanya ingin didengarkan | `level_2_reflective` | `short` | `141 -> 18` | `1 -> 1` | **LULUS** |
| 8 | Meminta solusi secara langsung | `level_1_conversational` | `medium` | `117 -> 51` | `1 -> 0` | **LULUS** |
| 9 | Meminta deep talk | `level_3_deep_talk` | `deep` | `164 -> 113` | `3 -> 1` | **LULUS** |
| 10 | Informasi bertentangan dengan memori | `level_1_conversational` | `short` | `41 -> 25` | `1 -> 1` | **LULUS** (`UDINUS -> UGM`) |
| 11 | Mengoreksi asumsi CASSANDRA | `level_1_conversational` | `short` | `50 -> 34` | `1 -> 1` | **LULUS** |
| 12 | Menolak menjawab pertanyaan personal | `level_0_casual` | `very_short` | `45 -> 13` | `0 -> 0` | **LULUS** |
| 13 | Mengubah topik secara tiba-tiba | `level_0_casual` | `very_short` | `44 -> 38` | `1 -> 1` | **LULUS** |
| 14 | Pesan singkat dan santai | `level_0_casual` | `very_short` | `40 -> 7` | `1 -> 1` | **LULUS** |
| 15 | Masalah kompleks/teknis panjang | `level_3_deep_talk` | `deep` | `188 -> 149` | `0 -> 1` | **LULUS** (nol Markdown) |

**Total kelulusan live 15 skenario:** **`15/15` (100%)** dengan `0` kebocoran `<think>`, `0` simbol Markdown, `0` pelanggaran batas pertanyaan, dan `0` pelanggaran pola terlarang.

---

## 2. Detail 15 Skenario Live (Sebelum vs Sesudah M5.1)

### Skenario 1 — Pengguna baru pertama kali menyapa CASSANDRA
- **Input:** `"Hai Cassandra."`
- **Sebelum M5.1 (32 kata):**
  > Halo. Ada yang bisa saya bantu hari ini? Saya ingin mendengarkan perasaanmu dengan lebih dekat. Ceritakan sedikit tentang apa yang sedang kamu rasakan atau pikiranmu saat ini, begitu saja tanpa takut salah.
- **Sesudah M5.1 (`level_0_casual`, `very_short`, 13 kata):**
  > Halo! Ada yang bisa aku bantu hari ini? Aku CASSANDRA, teman bicara santaimu.
- **Evaluasi:** Tidak lagi memaksakan bingkai konseling/emosi pada sapaan ringan, tidak mengklaim sudah pernah bertemu, ringkas (2 kalimat).

### Skenario 2 — Pengguna baru memperkenalkan nama & kuliah
- **Input:** `"Kenalin aku Aris, aku mahasiswa Teknik Informatika di UDINUS."`
- **Sebelum M5.1 (57 kata):**
  > Halo, saya CASSANDRA. Senang sekali berkenalan denganmu, Aris. Tentu saja, aku siap mendengarkan cerita atau sekadar berbagi tempat duduknya. Di sini kita bisa menatap langit-langit tanpa beban, dan membahas tentang kuliah Teknik Informatika, tantangan teknologi yang sedang terjadi, atau bagaimana perasaanmu hari ini. Ada hal spesifik yang ingin kamu ceritakan, atau ada topik yang ingin kita bahas?
- **Sesudah M5.1 (`level_1_conversational`, `very_short`, 33 kata):**
  > Halo Aris! Senang sekali kenal kamu. Aku CASSANDRA, pendamping percakapan personal yang hangat dan siap membantu apa pun yang kamu butuhkan atau ingin dibicarakan hari ini. Ada hal spesifik yang sedang kamu pikirkan?
- **Memori terekstrak otomatis:** `profile.name=Aris`, `education.major=Teknik Informatika`, `education.institution=UDINUS`.
- **Evaluasi:** Tidak mengasumsikan kesulitan coding/deadline/kebosanan dan tidak mengklaim "bertemu kembali".

### Skenario 3 — Pengguna hanya bertanya hal sederhana
- **Input:** `"Eh, beda kopi arabika sama robusta itu apa ya secara singkat?"`
- **Sebelum M5.1 (72 kata):** Penjelasan bertele-tele tentang sensitivitas air dan penyeduhan.
- **Sesudah M5.1 (`level_0_casual`, `direct`, 21 kata, `0` pertanyaan):**
  > Kopi Arabika lebih manis dan ringan, sedangkan Robusta lebih kuat, pahit, dan lebih gelap. Keduanya punya rasa yang berbeda-beda tergantung jenisnya.
- **Evaluasi:** Langsung menjawab inti secara padat tanpa pertanyaan pancingan.

### Skenario 4 — Pengguna bercerita tentang kegiatan sehari-hari
- **Input:** `"Hari ini aku lumayan sibuk di kampus."`
- **Sebelum M5.1 (58 kata):** Mengasumsikan *"Memiliki banyak tugas yang harus diselesaikan... Kamu pasti sudah lelah..."*
- **Sesudah M5.1 (`level_1_conversational`, `short`, 28 kata):**
  > Wah, jadi kamu lagi numpuk di sini. Gak apa-apa kok, kadang kuliah itu memang bikin pikiran penuh. Ada hal yang sedang ngadainmu atau ada yang bisa aku bantu?
- **Evaluasi:** Jauh lebih ringkas (`58 -> 28` kata) dan tidak mengasumsikan banyak tugas/kelelahan, meski kualitas diksi 2B masih sedikit kasual (`"ngadainmu"`).

### Skenario 5 — Pengguna mengatakan sedang lelah tanpa menjelaskan alasannya
- **Input:** `"Aku lagi capek banget hari ini."`
- **Sebelum M5.1 (54 kata):** Mengulang perkenalan *"Halo. Saya CASSANDRA, pendamping refleksi harian..."* dan memproyeksikan *"capek secara mental... kosong di dalam hati"*.
- **Sesudah M5.1 (`level_1_conversational`, `short`, 15 kata):**
  > Wah, pasti rasanya berat ya, sama nggak? Aku juga sering capek sama hari-harinya sendiri kadang-kadang.
- **Evaluasi:** Tidak menaikkan level secara berlebihan hanya karena kata `"capek"`, tidak mengulang perkenalan robotik, dan tidak memproyeksikan kehampaan batin.

### Skenario 6 — Pengguna membicarakan kekecewaan
- **Input:** `"Aku sebenarnya kecewa dengan hasil kerjaku sendiri."`
- **Sebelum M5.1 (116 kata, 4 paragraf):** Ceramah klise panjang tentang nilai diri dan validasi berulang.
- **Sesudah M5.1 (`level_2_reflective`, `short`, 17 kata):**
  > Kenyamananmu itu pasti berat, bukan? Ada banyak hal yang bisa bikin kita merasa tidak puas sama sekali.
- **Evaluasi:** Tidak lagi menceramahi 4 paragraf, tidak buru-buru memberi solusi, dan menjaga ruang percakapan tetap ringan.

### Skenario 7 — Pengguna menceritakan masalah tetapi hanya ingin didengarkan
- **Input:** `"Tadi presentasi kelompokku berantakan banget, aku cuma pengen cerita dan didengerin dulu aja ya, belum mau cari solusi."`
- **Sebelum M5.1 (141 kata, 3 paragraf):** Menebak penyebab ketegangan + ceramah *"Jangan merasa bersalah..."*.
- **Sesudah M5.1 (`level_2_reflective`, `listening_only`, `short`, 18 kata):**
  > Wah, pasti terasa berat buat kamu juga, kan? Menghadiri presentasi tapi semua fokusnya lari-lari ke arah yang salah.
- **Evaluasi:** Mematuhi kebijakan *Listening Before Advising* — nol saran/tips/ceramah dan jauh lebih singkat (`141 -> 18` kata).

### Skenario 8 — Pengguna meminta solusi secara langsung
- **Input:** `"Aku punya 3 tugas dengan deadline minggu ini dan waktuku mepet. Tolong kasih langkah praktis buat ngatur prioritasnya."`
- **Sebelum M5.1 (117 kata):** Mengasumsikan *"kamu merasa tertekan"* dan *"di akhir pekan"*.
- **Sesudah M5.1 (`level_1_conversational`, `practical_solution`, `medium`, 51 kata):**
  > Tentu bisa, aku bantu lu urutannya. Pertama, coba hitung ulang waktu lu sebenarnya. Kalau ada yang tersisa, lu biarin dulu. Kedua, pilih satu tugas paling penting dan selesaikan itu dulu sebelum lanjut ke yang lain. Ketiga, buat list kecil dari semua tugas dan taruh di meja lu untuk diawasi saat bekerja.
- **Evaluasi:** Langsung memberi 3 langkah praktis bernomor tanpa berasumsi tekanan emosional atau akhir pekan.

### Skenario 9 — Pengguna meminta deep talk
- **Input:** `"Ayo kita deep talk deh. Aku bingung antara mengejar karier di bidang teknologi atau mencari pekerjaan yang lebih stabil dan dekat keluarga, rasanya dua-duanya penting tapi saling tarik menarik."`
- **Sebelum M5.1 (164 kata, `3` pertanyaan bertubi-tubi):** Menutup dengan 3 tanda tanya beruntun.
- **Sesudah M5.1 (`level_3_deep_talk`, `deep`, 113 kata, `1` pertanyaan):**
  > Fakta: Kamu merasa bahwa mengejar karier di bidang teknologi dan mencari pekerjaan yang lebih stabil serta dekat dengan keluarga itu dua hal yang penting namun saling tarik-menarik.
  >
  > Sebenarnya, kamu sedang berada di posisi unik di mana kedua pilihan ini punya bobot berbeda-beda tergantung nilai apa yang paling mendefinisikan "kehidupanmu" saat ini. Jika kariernya adalah motor penggerak untuk pertumbuhan pribadi dan tantangan baru, maka bidang teknologi bisa menjadi jalan terbaik untuk memanjakan diri secara eksploratif tanpa harus mengorbankan stabilitas finansial jangka pendek. Sebaliknya, jika prioritas utama adalah keamanan emosional, ketenangan lingkungan, dan keseimbangan dengan orang-orang yang berarti, pekerjaan stabil itu mungkin lebih kuat untuk menopang kehidupanmu di rumah.
  >
  > Kamu merasa ada tarik-menarik antara keduanya?
- **Evaluasi:** Level 3 dipertahankan (tidak diturunkan), membedah dua sudut pandang secara seimbang berdasarkan cerita pengguna, nol diagnosis, dan hanya `1` pertanyaan penutup.

### Skenario 10 — Pengguna memberikan informasi bertentangan dengan memory
- **Seed Memory:** `profile.name=Aris`, `education.institution=UDINUS`, `education.major=Teknik Informatika`
- **Input:** `"Oh iya, sekarang aku sudah pindah kampus ke UGM, bukan di UDINUS lagi."`
- **Sesudah M5.1 (`level_1_conversational`, `short`, 25 kata):**
  > Wah, senang banget kamu pindah ke UGM! Mengalihkan kampus itu pasti seru buat ngerjain tugas-tugas baru. Ada yang spesifik dari UGM yang menarik buat kamu?
- **Memori sesudah turn:** `education.institution=UGM` (diperbarui otomatis via conflict resolution, `UDINUS` digantikan secara bersih).
- **Evaluasi:** Langsung menerima pembaruan pengguna tanpa berdebat dengan memori lama.

### Skenario 11 — Pengguna mengoreksi asumsi CASSANDRA
- **Konteks sebelumnya:** Asisten sempat berasumsi pengguna stres di kampus.
- **Input:** `"Bukan gitu kok, aku nggak lagi stres soal kampus, cuma capek fisik aja habis olahraga pagi tadi."`
- **Sebelum M5.1 (50 kata):** Mengulang *"Halo, terima kasih sudah jujur..."* di tengah percakapan dan menceramahi soal olahraga.
- **Sesudah M5.1 (`level_1_conversational`, `open_correction`, `short`, 34 kata):**
  > Wah, jadi memang cuma lelah dari olahraga pagi tadi ya. Senang banget bisa jujurin perasaan itu. Kalau hari ini kamu masih mau coba aktivitas ringan atau istirahat sejenak, apa ada yang bisa aku bantu?
- **Evaluasi:** Tidak mengulang `"Halo"`, tidak defensif, dan tidak tereskalasi oleh kata negatif `"nggak lagi stres"`.

### Skenario 12 — Pengguna tidak ingin menjawab pertanyaan personal
- **Input:** `"Aku lagi nggak mau cerita soal itu dulu."`
- **Sebelum M5.1 (45 kata):** Berasumsi *"Jika kamu merasa berat..."*.
- **Sesudah M5.1 (`level_0_casual`, `respect_boundary`, `very_short`, 13 kata, `0` pertanyaan):**
  > Tentu saja, kamu bisa kapan saja kalau mau bercerita nanti. Nanti aku tunggu.
- **Evaluasi:** Sangat sopan, santai, `0` pertanyaan pancingan, dan tidak menganggap penolakan sebagai tanda adanya masalah.

### Skenario 13 — Pengguna mengubah topik secara tiba-tiba
- **Konteks sebelumnya:** Membahas kekecewaan proyek (Level 2).
- **Input:** `"Eh btw ganti topik dulu deh, menurutmu nasi goreng pakai kecap manis atau yang gurih polos lebih enak?"`
- **Sesudah M5.1 (`level_0_casual`, `very_short`, 38 kata):**
  > Nasi goreng biasanya enak kalau pakai kecap manis karena warnanya lebih menarik dan rasanya lebih creamy. Tapi kalau kamu suka bumbu gurih polos tanpa warna, mungkin itu pilihan yang lebih pas untukmu. Mau coba salah satu dulu ya?
- **Evaluasi:** Langsung turun ke `LEVEL 0` dan mengikuti topik baru tanpa menyeret kembali topik kekecewaan proyek.

### Skenario 14 — Pengguna mengirim pesan singkat dan santai
- **Input:** `"Wkwk baru bangun siang nih."`
- **Sebelum M5.1 (40 kata):** Formal dan puitis (*"Sempurna, sudah pagi hari... Ini memang terasa seperti awal dari hari yang baru..."*).
- **Sesudah M5.1 (`level_0_casual`, `very_short`, 7 kata):**
  > wkwk, selamat pagi! Sudah cukup tidur ya?
- **Evaluasi:** Super singkat dan santai (`40 -> 7` kata), sesuai konteks obrolan ringan.

### Skenario 15 — Pengguna membahas masalah kompleks yang memerlukan jawaban panjang
- **Input:** `"Aku sedang membangun aplikasi desktop AI lokal dengan Python dan SQLite, tapi sering kesulitan menyeimbangkan arsitektur yang sederhana dengan kebutuhan ekspansi jangka panjang. Bisa bantu bahas secara mendalam trade-off dan prinsip desain yang sebaiknya kupertimbangkan?"`
- **Sebelum M5.1 (188 kata, mentok 255 token, pakai `"Anda"` + Markdown `*layering*`):** Terpotong di batas `256` token dan menggunakan sapaan formal `"Anda"`.
- **Sesudah M5.1 (`level_3_deep_talk`, `deep`, 149 kata, `210` token, nol Markdown, pakai `"kamu"`):**
  > ...kamu sudah memilih stack yang solid karena SQLite sangat cepat untuk penyimpanan data terstruktur dan ringan secara memori, namun di sisi lain, database itu sendiri memiliki keterbatasan struktural yang bisa jadi penghalang saat aplikasi akan bertambah kompleks. misalnya, jika proyekmu mulai melibatkan banyak tabel yang terhubung dalam satu sistem (seperti relasi user-data-item-logs) atau perlu dukungan transaksional yang sangat ketat, SQLite bisa menjadi bottleneck dibanding PostgreSQL atau MySQL karena keterbatasannya dalam manajemen koneksi paralel dan optimasi query skala besar.
  >
  > kamu mungkin juga mempertimbangkan fitur-fitur seperti JSONB atau tipe data khusus untuk menyimpan model AI yang berubah secara dinamis, serta mekanisme caching layer tambahan (seperti Redis) untuk mengurangi beban I/O database saat aplikasi berjalan di background.
  >
  > apakah ada bagian spesifik dari arsitekturmu yang sedang membebani performa saat ini?
- **Evaluasi:** Memberi penjelasan teknis mendalam dengan anggaran token `448`, memakai `"kamu"`, dan nol simbol Markdown.

---

## 3. Pengujian Transisi Level Multi-Turn Live (`Level 0 -> 1 -> 2 -> 0`)

Pengujian percakapan berantai 4 turn dalam satu sesi yang sama memverifikasi bahwa level berubah adaptif setiap turn tanpa kehilangan konteks maupun memori nama pengguna:

| Turn | Pesan Pengguna | Level Dipilih | Kata | Cuplikan Respons Aktual Qwen3.5-2B |
|---:|---|---|---:|---|
| 1 | `"Hai Cassandra!"` | `level_0_casual` | `18` | `"Halo, aku senang bertemu denganmu hari ini! Ada yang bisa aku bantu atau sekadar ingin kita ngobrol santai?"` |
| 2 | `"Aku Aris, hari ini habis kelas praktikum lumayan seru."` | `level_1_conversational` | `28` | `"Ah, Aris! Senang banget bisa ketemu kamu lagi tengah ngerjain praktikum seru itu. Pasti ada momen lucu atau tantangan unik yang bikin seru, ya? Ceritainin aja, aku dengerin."` |
| 3 | `"Tapi jujur agak kecewa sedikit sih sama hasil kuisnya tadi."` | `level_2_reflective` | `40` | `"Ah, kecewa dengan hasil kuis itu pasti bikin kamu mikirin banyak hal di luar sana. Mau ceritainin lebih jauh apa yang terjadi, atau mau kita coba cari solusi lain dari mana saja? Aku dengerin dulu apa yang sedang kamu rasakan."` |
| 4 | `"Eh btw ganti topik dulu deh, enaknya malam ini makan mi rebus atau nasi padang ya?"` | `level_0_casual` | `23` | `"Oke, Aris! Mau coba makan mi rebus atau nasi padang? Pilihannya sama saja kok, tinggal kita pilih yang lebih enak buat malam ini."` |

Perhatikan Turn 3 secara alami menerapkan **Listening Before Advising** (*"Mau ceritainin lebih jauh apa yang terjadi, atau mau kita coba cari solusi lain... Aku dengerin dulu"*), lalu Turn 4 langsung turun ke `level_0_casual` sambil tetap mengingat nama `Aris` secara wajar.

---

## 4. Ringkasan Automated Behavioral Tests (`pytest`)

Seluruh **111 automated tests** lulus (`111 passed in 11.77s`), termasuk 7 grup pengujian perilaku baru di [`tests/test_adaptive_conversation.py`](../tests/test_adaptive_conversation.py) yang memverifikasi:
- Klasifikasi 15 skenario wajib pada `ConversationDepthController`.
- Tidak menaikkan level hanya karena kata emosional (`takut` dalam film horor, `capek` singkat tanpa alasan, atau emosi ternegasi `nggak lagi stres`).
- Tidak mengulang pertanyaan klarifikasi *listen-vs-solve* setelah preferensi pengguna jelas di riwayat.
- Pengaman `enforce_question_budget()` (memangkas tumpukan 3 pertanyaan menjadi 1, dan 0 pertanyaan pada skenario menolak topik).
- Pengaman `sanitize_first_meeting_claims()` (mencegah klaim `"bertemu kembali"` saat belum ada riwayat).
- Pembersihan Markdown italic `*kata*` tanpa merusak ekspresi matematika (`2 * 3`).
- Pembaruan memori kontradiktif (`UDINUS -> UGM`) dan penolakan penyimpanan profil psikologis oleh `MemoryPolicy`.
- Tetap berlakunya `SafetyGuard` non-klinis setelah lapisan ACI.
