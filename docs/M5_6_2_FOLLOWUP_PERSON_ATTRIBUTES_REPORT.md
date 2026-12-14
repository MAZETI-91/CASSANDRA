# CASSANDRA M5.6.2 Lanjutan: Ekstraksi Lengkap Atribut Orang & Penyimpanan Permanen

**Tanggal:** 2026-12-13
**Branch:** `feature/qwen35-runtime` (belum di-commit)
**Status:** selesai. Pesan dari laporan masalah sekarang menyimpan semua atribut, dan CASSANDRA tidak menanyakannya lagi. Diperiksa dengan 1188 tes otomatis dan aplikasi desktop asli bersama Qwen3.5-4B. Skema database tetap v10, tanpa migrasi.

Lanjutan dari [M5.6.2](M5_6_2_SOCIAL_MEMORY_REPORT.md).

## 1. Akar masalah

Pesan yang dilaporkan:

> Aku punya pacar namanya Cinta Dina Puspita, orang-orang biasa manggil dia Cinta, tapi aku punya panggilan kesayangan khusus dia yaitu Cici.

| Letak | Bermasalah? | Penyebab |
| :--- | :--- | :--- |
| Ekstraksi | Ya, penyebab utama | "Orang-orang biasa manggil dia X" dan "panggilan kesayangan khusus dia yaitu X" tidak dikenali. Nama umum, panggilan dari pemilik, dan nama lengkap juga tidak dibedakan. |
| Konteks percakapan | Ya | Ekstraksi baru berjalan sesudah jawaban dikirim. Model tidak diberi tahu atribut yang baru disebut, padahal masih diizinkan mengajukan satu pertanyaan. |
| Upsert | Ya | Pencocokan hanya dengan nama yang persis sama, sehingga "Cinta itu pacarku" bisa membuat profil kedua. Sumber setiap nama tidak dicatat. |
| Penyimpanan | Tidak | SQLite menyimpan apa yang diterimanya. Nama panggilan tidak pernah sampai ke sana. |
| UI | Sebagian | Kolom yang dibaca sudah benar. Tetapi "Panggilan Pilihan" diisi nama utama saat kosong, sehingga kekurangannya tidak terlihat. |

**Mengapa 0 cerita terkait.** Tautan hanya dibuat saat cerita disimpan. Cerita lama tentang Cinta disimpan sebelum profilnya ada, jadi tidak pernah tertaut. Pesan di atas sendiri berisi identitas, bukan kejadian, sehingga memang tidak boleh menambah jumlah cerita.

## 2. Perbaikan

| Berkas | Fungsi utama | Peran |
| :--- | :--- | :--- |
| `core/person_names.py` (baru) | `read_introductions`, `read_name_statements` | Membaca siapa yang diperkenalkan dan siapa memanggilnya apa |
| `core/person_facts.py` (baru) | `read_facts` | Membaca fakta tetap: kesukaan, kuliah, kerja, asal, ulang tahun, sifat |
| `continual_learning/memory/person_extractor.py` (baru) | `PersonExtractor.learn`, `connect_stories` | Mencocokkan bacaan dengan orang yang benar dan menyimpannya |
| `continual_learning/memory/name_provenance.py` (baru) | `PersonNames`, `NameLedger` | Aturan pembaruan nama, dengan sumber setiap nama |
| `continual_learning/memory/fact_records.py` (baru) | `PersonFacts` | Fakta per orang, dengan sumber dan waktu |
| `core/person_briefing.py` (baru) | `people_guidance`, `drop_answered_questions`, `spell_names` | Memberi tahu model, membuang pertanyaan yang sudah terjawab, membetulkan ejaan nama |
| `continual_learning/memory/longitudinal_memory.py` | `upsert_person`, `name_person`, `note_facts`, `link_stories` | Pembaruan idempoten pada profil yang sama |
| `continual_learning/person_registry.py` | `PersonRegistry.attributes` | Semua atribut dalam bentuk yang diminta spesifikasi |
| `continual_learning/memory/memory_retriever.py` | `_build_longitudinal_lines` | Memisahkan panggilan orang lain dari panggilan pemilik |
| `core/inference.py` | `generate_reply`, `_check_reply` | Menyimpan sebelum menjawab, memeriksa sesudahnya |
| `desktop/main.py`, `desktop/speaker_sessions.py` | `learn_people`, `connect_stories` | Pesan yang dijawab tanpa model ikut dipelajari, cerita lama ditautkan saat aplikasi dibuka |
| `desktop/ui/memory_dialog.py` | Tab "2. Orang" | Nilai yang benar-benar tersimpan, "-" bila kosong, rincian beserta sumbernya |
| `core/conversation_state.py`, `core/conversation_depth.py`, `core/attribution.py` | pencocokan nama | "Jatuh cinta" tidak lagi dianggap menyebut Cinta |

### Aturan penyimpanan

- Profil yang sudah ada diperbarui. Nilai kosong tidak menimpa nilai tersimpan.
- Alias baru ditambahkan, yang lama tetap. Panggilan baru tidak mengubah nama utama.
- Pesan yang sama dua kali tidak menambah apa pun, hanya waktu terakhir disebut yang berubah.
- `OWNER_CONFIRMED` tidak turun karena ekstraksi ulang. Hanya koreksi dari pemilik yang mengubahnya.
- "Cici" dicatat sebagai panggilan dari Aris, bukan nama pilihan Cinta sendiri. Model diberi tahu bahwa nama yang Cinta sendiri sukai belum diketahui.
- Jika jawaban gagal atau dibatalkan, atribut dari pesan itu ditarik kembali bersama pesannya.

### Tiga jenis data

| Jenis | Isi | Tempat |
| :--- | :--- | :--- |
| Atribut | Nama, alias, panggilan, hubungan | `memory_people`, `relationship_records` |
| Fakta tentang orang | "suka kopi susu" | `memory_people.relevant_context_json` |
| Cerita | Kejadian yang benar-benar diceritakan | `memory_episodes`, ditautkan lewat `memory_episode_people` |

Hanya jenis ketiga yang dihitung sebagai cerita terkait.

## 3. Hasil pengujian

### Satu pesan, aplikasi desktop dan Qwen3.5-4B

> **CASSANDRA:** Wah, keren sekali kalau kamu punya panggilan spesial kayak "Cici" buat pacarmu yang namanya lengkap itu. Jadi aku udah tau kalau pacarmu itu adalah Cinta Dina Puspita yang biasa orang panggil Cinta.

### Bertahap

> **Aris:** Aku punya pacar namanya Cinta Dina Puspita.
>
> **CASSANDRA:** Wah, keren sih punya pacar sekelas Cinta Dina Puspita. Dia lagi apa aja atau ada cerita seru dari dia?
>
> **Aris:** Orang-orang biasa memanggilnya Cinta.
>
> **CASSANDRA:** Ah iya, jadi dia itu lebih akrab dipanggil Cinta saja. Jadi kalau dia bilang sesuatu hari ini, biasanya cuma sebut nama "Cinta" ya.
>
> **Aris:** Aku punya panggilan khusus buat dia, Cici.
>
> **CASSANDRA:** Oh, jadi kamu panggilnya Cici. Itu panggilan yang sangat manis dan spesial untuk dia.

Setelah aplikasi ditutup dan dibuka lagi (skenario satu pesan):

> **Aris:** Orang-orang manggil dia apa, dan aku manggil dia apa?
>
> **CASSANDRA:** Orang lain biasa memanggilnya "Cinta", sedangkan kamu punya panggilan sendiri untuknya yaitu "Cici".

### Sepuluh butir yang diminta

| | Diperiksa | Satu pesan | Bertahap |
| :--- | :--- | :---: | :---: |
| 1 | Satu profil dibuat | Lulus | Lulus |
| 2 | Nama utama Cinta Dina Puspita | Lulus | Lulus |
| 3 | Alias Cinta | Lulus | Lulus |
| 4 | Panggilan khusus Cici | Lulus | Lulus |
| 5 | Hubungan pacar (`PARTNER`) | Lulus | Lulus |
| 6 | `OWNER_CONFIRMED` tetap | Lulus | Lulus |
| 7 | Tidak ada pertanyaan berulang | Lulus | Lulus |
| 8 | Tidak ada duplikat setelah informasi tambahan | Lulus | Lulus |
| 9 | Tetap ada setelah restart | Lulus | Lulus |
| 10 | Tampil benar di UI | Lulus | Lulus |

### Jumlah pemeriksaan

| Pengujian | Hasil |
| :--- | :--- |
| Tes otomatis | 1188 lulus |
| `scripts/verify_person_attributes_desktop.py` (baru), empat kali buka aplikasi | 145 dari 145 |
| `scripts/verify_m56_social_identity_desktop.py`, alur M5.6 dan M5.6.2 | 156 dari 156 |

Uji langsung menemukan dua masalah yang tidak terlihat oleh tes otomatis, dan keduanya sudah diperbaiki:

- Model sesekali salah mengeja nama ("Cintadina Puspita", "Cintu"). Ejaan sekarang dibetulkan menurut nama yang tersimpan.
- Setelah restart, model berkata "dia lebih suka dipanggil Cici", padahal itu panggilan dari Aris. Sesudah data untuk model diperjelas, 23 dari 24 jawaban ulang menyebut dengan benar siapa memakai panggilan yang mana.

## 4. Bukti dari SQLite

Dibaca langsung dari berkas database uji, di luar kode memori aplikasi. Seluruh kolom yang dibandingkan identik sebelum dan sesudah restart, pada kedua skenario.

| Kolom | Sebelum restart | Sesudah restart |
| :--- | :--- | :--- |
| `canonical_name` | Cinta Dina Puspita | Cinta Dina Puspita |
| `aliases_json` | `["Cinta"]` | `["Cinta"]` |
| `preferred_reference` | Cici | Cici |
| sumber "Cinta" | `common_alias`, `OWNER_STATEMENT` | `common_alias`, `OWNER_STATEMENT` |
| sumber "Cici" | `owner_nickname`, `OWNER_STATEMENT` | `owner_nickname`, `OWNER_STATEMENT` |
| `relationship_type` | partner | partner |
| `verification_status` | OWNER_CONFIRMED | OWNER_CONFIRMED |
| Jumlah orang | 1 | 1 |
| Jumlah cerita (satu pesan) | 0 | 0 |
| Cerita tertaut (bertahap, setelah satu kejadian diceritakan) | 1 | 1 |

### Profil Cinta yang sudah ada

Diuji pada salinan `data/cassandra.db`:

| | Sebelum | Setelah aplikasi dibuka |
| :--- | :--- | :--- |
| Profil | 1 | 1, ID tetap sama |
| Panggilan pilihan | kosong | Cici |
| Alias | kosong | Cinta |
| Cerita tertaut | 0 | 1 |

Kedua panggilan diambil dari cerita yang dulu disimpan Aris sendiri. Pembukaan kedua tidak mengubah apa pun. Database produksi tidak ditulis selama pekerjaan ini: hash berkasnya sama sebelum dan sesudah seluruh pengujian.

## 5. Pemeriksaan UI

Jendela memori dibuka dengan klik di aplikasi yang berjalan. Baris Cinta menampilkan:

| Nama Utama | Panggilan Pilihan | Alias | Hubungan | Status Hubungan | Cerita Terkait |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cinta Dina Puspita | Cici | Cinta | Pasangan / Pacar | Aktif · Terkonfirmasi Pemilik (OWNER_CONFIRMED) | 0 cerita, atau 1 setelah ada kejadian |

Panel rincian menampilkan identitas, fakta, cerita, dan riwayat hubungan, masing-masing dengan sumbernya. Jendela yang sedang terbuka dimuat ulang setiap kali memori berubah, dan baris yang dipilih tetap terpilih (diperiksa lewat kode dan tes otomatis).

Tombol Tambah Alias, Ubah Panggilan, Edit Info / Hubungan (Simpan dan Batal), dan Arsipkan sudah diklik satu per satu. PIN yang diketik sebagai fakta ditolak, dan penolakannya diberitahukan.

## 6. Yang belum selesai

- **Daftar tanpa pemisah jelas.** "Budi sama Andi temenku" hanya mencatat Andi, dan "Rara dan Riri" belum dibaca sebagai dua orang.
- **Jawaban satu kata.** Bila CASSANDRA bertanya "siapa namanya?" dan dijawab "Cinta" saja, nama itu belum tercatat.
- **Nama dengan singkatan atau gelar bertitik,** seperti "M. Rizky" dan "Dr. X".
- **Fakta hanya dari pola kalimat yang dikenal** dan dari ucapan pemilik sendiri. Kabar dari orang lain, dugaan, kesehatan, dan agama sengaja tidak dicatat otomatis.
- **Pencarian terbalik,** misalnya "siapa yang suka kopi?", belum memakai fakta orang.
- **Kalimat model tidak selalu rapi.** Datanya benar, tetapi model 4B kadang menyusun kalimat yang janggal, dan 1 dari 24 jawaban uji masih mencampur panggilan umum dengan panggilan khusus.

## 7. Menjalankan ulang pemeriksaan

```powershell
python -m pytest -q
python scripts/verify_person_attributes_desktop.py --out <folder kosong>
```

Skrip kedua memakai database sementara dan tidak membuka `data/cassandra.db`.
