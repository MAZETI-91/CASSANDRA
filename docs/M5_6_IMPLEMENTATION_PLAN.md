# M5.6: Rencana Implementasi Pengenalan Orang Otomatis

**Tanggal:** 2026-12-12
**Dasar:** audit kode M5.5 (belum di-commit) dan `data/cassandra.db` skema 8

## 1. Yang salah di M5.5

M5.5 menyatukan tiga hal yang seharusnya terpisah: siapa pemilik perangkat, siapa yang sedang mengetik, dan ruang memori mana yang dipakai. Ketiganya diwakili satu `profile_id` aktif. Akibatnya, orang yang mengetik hanya bisa berganti lewat pergantian profil aplikasi, dan layar pilih pengguna menjadi syarat untuk mulai mengobrol.

## 2. Hasil audit

| Bagian | Dipakai oleh | Keputusan |
| :--- | :--- | :--- |
| `profile_id`, `active_profile()`, trigger, `ProfileContext.bound()` | semua penyimpanan | **Tetap.** Menjadi batas kepemilikan internal, tidak terlihat pengguna |
| `user_profiles`, `conversation_sessions`, tinjauan kepemilikan | sesi, dialog pemilik | **Tetap**, ditambah kolom |
| `ProfileNotSelectedError` (gagal kalau tidak ada profil) | semua kueri pribadi | **Tetap** |
| Blok identitas dan koreksi sapaan di `core/identity.py` | prompt, sapaan awal | **Diubah** menjadi pembicara aktif |
| Deteksi "orang lain mengetik" | `inference.py`, `memory_extractor.py` | **Diubah** menjadi penentu pembicara sebelum model dipanggil |
| `desktop/profile_sessions.py` | `main.py` | **Ditulis ulang** sebagai `desktop/speaker_sessions.py` |
| `desktop/ui/profile_picker.py`, tombol dan menu "Ganti pengguna", `--profile` | `main.py`, jendela, tray | **Dihapus** |
| Tombol konfirmasi yang mengganti kotak ketik | `chat_panel.py` | **Dihapus**, diganti pertanyaan biasa di obrolan |
| Penantian pilihan profil di `startup_manager.py` | startup | **Dihapus** |
| `desktop/ui/profile_dialog.py` | dialog memori | **Diubah** menjadi daftar orang yang dikenal |

Temuan lain yang ikut diperbaiki:

1. Setelah "Hapus Semua Memori", dua tinjauan kepemilikan menunjuk ke data yang sudah tidak ada.
2. Kalimat seperti "Aku cerita ya, Cici mengambil jurusan Psikologi" bisa tersimpan sebagai jurusan milik pembicara.
3. Nama yang belum tersimpan ("Cici kemarin sakit") tidak menjadi subjek di kartu konteks.
4. Preferensi gaya bicara tersimpan, tetapi hanya sampai ke prompt kalau kebetulan cocok dengan kata di pesan.

## 3. Rancangan

```
pesan ──> ActiveSpeakerContext ──> sesi pembicara ──> InferenceEngine ──> ekstraksi memori
            │  klaim, koreksi,         │  ruang memori      │  blok identitas     │  atribusi:
            │  serah terima            │  (profile_id)      │  preferensi orang   │  siapa, tentang siapa
            └─ PersonRegistry          └─ izin              └─ ConversationState  └─ hanya di ruang pembicara
```

| Konsep | Wujud |
| :--- | :--- |
| Device Owner | baris `owner` di `user_profiles`; aplikasi selalu dibuka sebagai dia |
| Person Registry | `PersonRegistry`: orang yang pernah mengobrol dan setuju diingat, digabung dengan orang yang diceritakan pemilik |
| Active Speaker | `ActiveSpeaker` di sesi: nama, bukti, tingkat keyakinan, ruang memori |
| Attribution | `StatementAttribution`: pembicara, subjek, fakta/opini/dugaan/koreksi, langsung/katanya, waktu, keyakinan |
| Social Intelligence | pernyataan gaya per orang dari `core/social_profile.py`, dipakai `ConversationDepthController` |

Aturan yang dipegang:

- **Menjauh dari pemilik tidak perlu bukti, kembali ke pemilik perlu.** Pindah ke orang lain hanya mengurangi akses, jadi "Aku Cici" langsung berlaku. Kembali lewat teks membuka memori biasa, tetapi alamat terenkripsi baru muncul di obrolan setelah pemilik menekan tombol "Ini Aris".
- **Ragu berarti bertanya sekali, lalu memilih akses paling kecil.** Pertanyaan yang tidak dijawab membuat pembicara dianggap belum dikenal.
- **Tidak ada data orang baru sebelum ia setuju.** Obrolannya hanya ada di RAM sampai ia menjawab boleh.
- **Menyebut nama tidak pernah membuat identitas.**

## 4. Migrasi database (skema 8 ke 9)

Hanya menambah kolom, semuanya boleh kosong:

| Tabel | Kolom |
| :--- | :--- |
| `user_profiles` | `known_person_id`, `consented_at` |
| `conversation_sessions` | `identity_evidence`, `identity_confidence` |
| `memory_items`, `memory_episodes` | `attribution_json` (kosong = dibuat sebelum M5.6) |

Cadangan terverifikasi dibuat otomatis sebelum migrasi. Migrasi dicoba dulu pada salinan dan dibandingkan baris per baris.

## 5. Risiko

| Risiko | Penanganan |
| :--- | :--- |
| Teks bukan bukti identitas; siapa pun bisa mengetik "aku Aris" | Dicatat sebagai batasan. Data sensitif tidak muncul di obrolan dari klaim teks saja |
| Pembicara salah ditebak, memori masuk ke ruang yang salah | Koreksi menanyakan siapa yang mengetik pesan terakhir, lalu menarik simpanan giliran itu tanpa menghapus riwayatnya |
| Kalimat biasa terbaca sebagai perkenalan ("aku capek") | Nama yang belum dikenal hanya diterima dari perkenalan eksplisit; sisanya ditanyakan |
| Konteks orang sebelumnya terbawa ke model | Riwayat dipisah per orang, konteks mesin dikosongkan, permintaan pertama tanpa cache prompt |
| Prompt terlalu panjang untuk 2048 token | Preferensi dibatasi dan hanya yang relevan |
| Regresi M5.1 sampai M5.5 | Seluruh tes lama dijalankan; tes layar pilih pengguna diganti tes alur baru |
| Perubahan data produksi | Migrasi hanya menambah kolom, ada cadangan dan pembanding |

## 6. Urutan kerja

1. Buka langsung sebagai pemilik, hapus layar pilih pengguna.
2. Registry, pembicara aktif, klaim, konfirmasi, koreksi.
3. Atribusi di kartu konteks, ekstraksi, penyimpanan, dan pengambilan memori.
4. Preferensi per orang di pengatur gaya percakapan.
5. Antarmuka suara, kamera, dan layar, tanpa implementasi.
6. Tes otomatis, uji desktop nyata, latihan migrasi, migrasi, laporan.
