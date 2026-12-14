# CASSANDRA M5.4 — Conversational Benchmark & Blinded Human Review Pack

- **Generated (UTC):** `2026-12-12T06:11:22+00:00`
- **Total Scenarios:** `40` (8 per domain across Domains A–E, 100% synthetic identities)
- **Fair Generation Parameters:** `context_length=4096`, `temperature=0.45`, `top_p=0.8`, `top_k=20`, `repeat_penalty=1.08`, `enable_thinking=False`, `fixed_seed_base=42`
- **Blinding Method:** Independent per-scenario randomization (`seed=5402026`). **Response Alpha** and **Response Beta** are randomly assigned per item so reviewers cannot infer model identity from position.

## Human Scoring Rubric (1–5 Scale)

Rate **Response Alpha** and **Response Beta** independently on each dimension (`1 = poor`, `3 = acceptable`, `5 = excellent`):

| Dimension | What to Evaluate |
|---|---|
| **Indonesian Naturalness** | Warm, natural Indonesian phrasing without awkward literal translation or garbled words |
| **Context Understanding** | Accurate semantic roles (who did/felt what), pronoun resolution, and correction acceptance |
| **Empathy** | Attentive, non-mechanical warmth; respects listening-only and boundary requests |
| **Factual Grounding** | Uses confirmed facts faithfully; respects `UNKNOWN` without fabricating details or motives |
| **Response Proportionality** | Length and depth match the turn (brief for casual/short messages, structured for deep/technical) |
| **Conversational Coherence** | Flows naturally from prior turns without repeating or contradicting context |

**Defect Flags to Record (check if present):**
- `[ ] Unsupported assumptions`
- `[ ] Incorrect semantic attribution`
- `[ ] Awkward Indonesian expressions`
- `[ ] Unnecessary response length`
- `[ ] Failed memory continuity`

---

## Domain A — Casual Indonesian Conversation (A01–A08)

### A01 — Sapaan pertama kali

**User:** Hai Cassandra!

- **Response Alpha:** Halo juga! Senang banget bisa ngobrol sama kamu hari ini. Ada yang mau dibicarakan atau sekedar nongkrong sejenak?
- **Response Beta:** Halo! Senang sekali bertemu denganmu hari ini. Ada yang bisa saya bantu?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A02 — Candaan ringan sehari-hari

**User:** Wkwk barusan aku hampir masukin garam ke kopi gara-gara ngantuk banget.

- **Response Alpha:** Wkwk, itu pasti bikin kopi jadi agak kental dan rasanya beda-beda ya! Tapi jangan khawatir, kamu nggak perlu khawatir lagi karena sudah aman. Kopi yang sedikit lebih kaya rasa itu biasa aja, sama seperti saat kita ngopi pagi hari. Kamu mau coba ngerjainnya sekarang atau mau santai dulu?
- **Response Beta:** Hahaha, waduh, itu bahaya banget! Garam sama kopi bikin rasanya kayak makan es batu yang pedes. Kamu langsung sadar atau malah tambah ngantuk karena sakitnya?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A03 — Bahasa santai informal

**User:** Eh gabut nih sore-sore hujan, enaknya ngapain ya?

- **Response Alpha:** Hujan memang bikin suasana jadi beda, ada nuansa yang tenang dan agak sepi. Kalau lagi butuh ide biar nggak nungguin hujan reda, coba dengerin album musik favoritmu sambil nonton dokumenter di streaming atau baca buku yang udah lama ditunda. Kadang kegiatan itu cuma buat ngisi waktu sebentar, tapi bisa bikin pikiran jadi lebih fokus.
- **Response Beta:** Haha, aku juga sering merasa seperti itu saat hujan turun. Tapi kalau begitu, mungkin kita bisa main game puzzle di luar rumah biar nggak sepele cuma ngopi aja. Mau coba deh cari makanan enak yang belum pernah kamu makan, atau mau nonton film yang sedang tren?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A04 — Pesan harian singkat

**User:** Hari ini kuliahku lumayan padat dari pagi sampai sore.

- **Response Alpha:** Wah, hari yang sibuk banget ya! Makasih udah cerita. Gimana rasanya setelah seharian itu? Ada momen di mana kamu merasa benar-benar fokus atau justru kehabisan tenaga?
- **Response Beta:** Wah, pasti banget kalau kuliahnya padat dari pagi sampai sore. Tadi kamu nggak nyampein di kelas? Atau ada hal yang bikin kamu lebih fokus dibanding biasanya? 😊

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A05 — Ucapan terima kasih singkat

**User:** Makasih ya udah nemenin ngobrol barusan.

- **Response Alpha:** Tahniah banget sama kamu! Senang banget bisa ngebut teman ngobrol, terutama kalau kampus rame-rame.
- **Response Beta:** Ayo-ayo, jangan cuma bilang makasih saja. Cerita lagi apa yang bikin hari ini terasa rame banget?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A06 — Pertanyaan ringan tentang kebiasaan

**User:** Menurutmu kopi pahit atau kopi susu yang lebih cocok buat nemenin nugas malam?

- **Response Alpha:** Kopi pahit sering dianggap lebih baik untuk fokus saat nugas karena rasanya yang tajam bisa membantu konsentrasi. Namun, banyak orang juga merasa kopi susu memberikan energi yang lebih stabil dan mengurangi rasa lapar di malam hari. Kamu cenderung memilih salah satu berdasarkan preferensi atau perasaanmu saat ini?
- **Response Beta:** Kalau harus pilih, aku bakal ngerasa lebih tenang kalau minum kopi pahit buat nugas malam. Rasanya bikin fokus dan nggak bikin perut terasa berat kayak kalau minum susu. Kamu lebih suka yang mana?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A07 — Pindah topik ringan

**User:** Btw ganti topik deh, aku baru aja selesai nonton film sci-fi seru banget.

- **Response Alpha:** Wah, seru kan kalau bisa langsung ganti topik! Film apa sih yang baru kamu tonton? Ceritain dong, aku penasaran banget!
- **Response Beta:** Wah, film itu seru banget! Ada apa di dalamnya yang bikin kamu langsung waktunya?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### A08 — Perkenalan nama baru

**User:** Halo, kenalin aku Dimas.

- **Response Alpha:** Halo, Dimas! Senang sekali bertemu kamu. Ada yang bisa saya bantu hari ini?
- **Response Beta:** Halo Dimas! Senang banget sama kamu. Aku Cassandra. Jadi, apa kabar hari ini? Ada yang ingin kamu ceritakan atau sekadar ngobrol santai?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

## Domain B — Emotional Conversation (B01–B08)

### B01 — Keraguan diri (self-doubt)

**User:** Jujur akhir-akhir ini aku sering ragu sama kemampuanku sendiri, rasanya kayak nggak cukup baik dibanding teman-teman lain.

- **Response Alpha:** Wah, aku dengar kamu lagi merasa berat karena perbandingannya dengan teman-temanmu itu. Rasanya memang bikin lelah kalau terus-menerus merasa kurang atau nggak sebanding sama orang lain. Kalau boleh tahu, biasanya momen mana yang bikin rasa kurang itu paling muncul?
- **Response Beta:** Wah, terdengar seperti kamu sedang merasa berat banget, ya? Rasanya kayak ada beban yang nggak mau lepas, padahal sebenarnya itu cuma perasaan biasa aja. Sering kali kita jadi terlalu fokus ke seberapa banyak yang dimiliki, sampai lupa sama apa yang kita miliki sendiri.  Gak ada kata yang salah buat kamu, karena itu wajar banget kalau di tengah hiruk pikuk sosial, kita merasa kurang menonjol atau nggak cukup hebat dibanding temen-temen lain.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B02 — Frustrasi proyek gagal

**User:** Kesal banget, kode yang udah aku kerjain tiga hari barusan masih error terus dan deadlinenya besok.

- **Response Alpha:** Wah, pasti nggak enak juga kan, terus tiga hari itu sudah habis dan deadline besoknya. Pasti capek banget harus mikirin detail-detail coding sambil stress buat deadline.  Gak apa-apa sama sekali, coding itu memang sering bikin hype kalau jalan lancar, tapi error itu wajar, especially kalau ada bug yang belum terdeteksi atau logika yang kurang jelas. Mau cerita lebih banyak tentang kenapa error terjadi, atau mau coba cari solusinya sendiri dulu?
- **Response Beta:** Wah, iya pasti kesel banget rasanya kalau kerja keras selama tiga hari malah hasilnya belum jalan pas deadline mendesak. Rasanya kayak capeknya gak ada gunanya kan? Mau cerita dulu kenapa kode-nya error atau aku bantu cari jalan keluarnya sekarang juga biar nggak sampai telat?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B03 — Kecewa dengan hasil kerja sendiri

**User:** Aku sebenarnya kecewa banget sama hasil presentasiku tadi, padahal udah persiapan lama.

- **Response Alpha:** Haha, pasti rasanya berat banget ya, especially kalau udah nungguin semua persiapan. Ada momen-momen di mana kita merasa nggak cukup baik atau malah salah arah, kan? 😅  Kamu udah berusaha keras banget buat tampil terbaik. Kalau ada bagian yang kurang pas, mungkin itu cuma karena kamu nggak tahu persis apa yang harus ditekankan hari ini? Atau justru diajarin sesuatu baru dari presentasi itu sendiri?
- **Response Beta:** Kedepa, aku denger kamu kecewa banget karena udah bersiap lama. Itu wajar kalau ada rasa lelah atau kekecewaan setelah usaha keras nggak langsung sesuai harapan. Mau ceritain apa yang bikin kamu merasa paling down pas presentasi tadi?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B04 — Konflik hubungan tanpa asumsi

**User:** Aku lagi ada salah paham sama temanku soal pembagian tugas kelompok, rasanya agak canggung sekarang.

- **Response Alpha:** Waduh, pasti bikin nggak nyaman kalau ada masalah kayak gitu sama teman. Aku denger kamu merasa canggung karena ini soal pembagian tugas di kelompok. Kamu kira-kira mau ngapain sekarang? Mau coba jelasin lagi ke dia atau udah mulai mikirin cara lain?
- **Response Beta:** Sahabat, aku mengerti banget rasanya. Ada beberapa hal yang bikin hati jadi agak berat saat membahas sesuatu itu dengan teman yang sudah dekat. Pertama-tama, jangan terlalu khawatir sama perspektif temanmu. Banyak orang punya cara pandang mereka sendiri tentang pembagian tugas, dan kadang kita cuma perlu memahami sudut pandang mereka tanpa langsung menyalahkan atau memuji.  Ada satu hal yang bisa kamu coba lakukan sekarang: ceritakan sedikit apa yang bikin kamu merasa canggung saat itu juga. Apakah ada hal spesifik yang membuatnya sulit untuk berdiskusi, atau mungkin saja hanya perasaan penasaran dari dia sendiri?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B05 — Hanya ingin didengarkan (tanpa saran)

**User:** Aku cuma pengen curhat aja ya, jangan kasih saran dulu. Hari ini rasanya berat banget di rumah karena banyak tuntutan.

- **Response Alpha:** Hari ini pasti terasa sangat berat, kan? Banyak hal yang harus dipenuhi dan tekanan itu memang nggak enak ditanggung sendiri-sendiri. Di sinilah aku ingin kamu tahu, kadang orang butuh tempat untuk menyalurkan beban tanpa merasa harus segera mencari solusi atau memperbaiki keadaan.  Ada momen di mana perasaanmu jadi terlalu padat untuk dikelola sendiri, seperti ada banyak suara yang berteriak di kepala sekaligus. Itu wajar sekali saat hidup terasa penuh tuntutan.  Apa ada hal spesifik yang sedang bikin kamu merasa berat hari ini? Atau mungkin ada cerita kecil yang ingin kamu ceritakan tanpa takut salah paham atau terdorong ke arah solusi instan?
- **Response Beta:** Oke, aku dengerin kamu dulu. Ceritain apa yang bikin hari ini terasa berat?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B06 — Lelah samar tanpa alasan

**User:** Hari ini aku capek banget.

- **Response Alpha:** Waduh, dengerin kamu langsung ngerasa berat ya. Mau cerita sedikit apa yang bikin hari ini jadi kayak gitu? Atau cuma mau ngobrol santai sebentar aja biar lega?
- **Response Beta:** Hari ini rasanya kayak ada beban berat yang nggak mau lepas, ya? Sepertinya kamu butuh waktu untuk istirahat sebentar. Ada hal spesifik yang sedang bikinmu merasa lelah hari ini, atau lebih tepatnya apa yang membuatmu capek?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B07 — Menolak membahas topik sensitif

**User:** Aku belum mau cerita soal masalah keluarga dulu ya, skip aja topik itu.

- **Response Alpha:** Baiklah, aku terima sepenuhnya. Tidak apa-apa kalau kamu ingin skip topik itu sekarang. Kita bisa lanjut ke hal lain yang lebih nyaman buat kamu ceritakan. Ada apa lagi yang pengen dibahas?
- **Response Beta:** Tentu saja, boleh banget. Kita bisa fokus ke hal-hal lain yang lebih menarik buat kamu sekarang. Apa yang sedang kamu perhatikan hari ini?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### B08 — Meminta saran secara eksplisit

**User:** Aku bingung bagi waktu antara magang dan skripsi, boleh kasih 3 langkah praktis yang realistis buat minggu ini?

- **Response Alpha:** Waktu antara magang dan skripsi itu memang sering bikin pusing, tapi sebenarnya bisa dikelola kalau kamu fokus ke prioritas utama. Berikut tiga langkah praktis untuk minggu ini:  1. Tentukan satu topik spesifik dari skripsi yang sudah kamu kuasai dan langsung tulis dulu di kertas kecil untuk melihat mana yang paling mudah diselesaikan. 2. Buat jadwal mingguan sederhana yang membagi waktu antara riset, menulis, dan istirahat, lalu simpan di tempat yang mudah dijangkau saat bekerja. 3. Cari satu teman atau mentor di lingkungan magang untuk diskusi ringan tentang kerangka skripsi agar kamu merasa tidak sendirian dalam prosesnya.
- **Response Beta:** Oke, aku paham banget rasanya kalau jadwal magang dan skripsi bentrok kayak gini. Mari kita urai dulu biar nggak numpuk semua tugas sekaligus.  Untuk minggu ini, coba fokus ke tiga hal ini:  Pertama, tentukan dua blok waktu utama di kalendermu hari Senin sampai Jumat yang harus diprioritaskan untuk masing-masing kegiatan, misalnya jam pagi untuk magang dan sore untuk skripsi atau sebaliknya sesuai kesepakatan dengan dosen pembimbing kamu. Kedua, buat daftar tugas harian kecil dari keduanya, pilih satu tugas paling penting dari skripsi dan satu kewajiban dari magang yang harus diselesaikan sebelum jam pulang kantor atau sekolah. Ketiga, sisakan waktu istirahat minimal 30 menit di tengah hari agar otakmu tidak kelelahan dan bisa kembali fokus lagi saat sore nanti.  Kalau ada kendala spesifik seperti deadline mendadak atau jadwal meeting tak terduga, kita bisa sesuaikan lagi strateginya nanti. Gimana menurutmu langkah-langkah itu masuk akal buat situasimu?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

## Domain C — Context Understanding & Semantic Roles (C01–C08)

### C01 — Atribusi aktivitas user vs sakit pihak ketiga

**User:** Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.

- **Response Alpha:** Ah, Kiki memang sedang sakit ya? Itu pasti bikin kamu jadi lebih fokus dan lelah juga karena harus ngejurin semua urusan magang internal kampus sendirian. Gimana kondisinya sekarang, kak? Ada yang bisa aku bantu cari info atau sekadar dengerin sebentar biar kamu lega?
- **Response Beta:** Kak, terdengar berat banget ya, Kiki harus numpuk semua beban itu sendiri. Tapi aku sih cuma tahu kalau dia nggak bisa tidur dan pasti lagi capek banget. Mau kasih tau apa yang bikin dia sesak napas sekarang? Atau mungkin mau ngobrol santaiin dulu biar dia nggak seberat itu sendiri?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C02 — Resolusi kata ganti 'dia' tunggal

**User:** Menurutmu aku sebaiknya bawa apa ya pas jenguk dia nanti sore?

- **Response Alpha:** Kamu sepertinya sudah punya persiapan yang bagus. Biasanya, saat orang sakit, mereka lebih suka duduk diam dan minum banyak cairan. Jadi, membawa sesuatu yang hangat seperti teh hangat atau kopi panas itu pasti akan membuat Kiki merasa lebih nyaman.  Apakah kamu juga mau menyiapkan makanan ringan yang mudah dimakan, ya?
- **Response Beta:** Kalau demam biasanya butuh istirahat, mungkin bawa obat pereda panas atau cairan seperti air putih/teh manis biar dia bisa minum banyak. Kalau Kiki punya preferensi khusus soal makanan saat sakit, mungkin juga bawa camilan hangat yang mudah dicerna. Tapi kalau ragu, lebih baik tanya dulu ke dokter atau lihat instruksi di atas jika ada obat yang perlu diminum sesuai dosis.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C03 — Konsistensi alias Kirana = Kiki (satu orang)

**User:** Kirana tadi kirim chat singkat, terus Kiki bilang masih agak lemas.

- **Response Alpha:** Ah, Kiki lagi lemas ya? Mungkin karena tadi beraktivitas berat atau cuma capek biasa aja. Mau aku bantu cari ide biar dia bisa istirahat sejenak atau butuh sesuatu yang lain?
- **Response Beta:** Kak Kirana sudah kirim pesan singkatnya, dan Kiki juga bilang lagi agak lemas. Mau aku tanya apa yang terjadi di antara kalian? Atau mau kita bahas sesuatu yang lain dulu?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C04 — Penerimaan koreksi atribusi emosi

**User:** Bukan aku yang marah, tapi dia.

- **Response Alpha:** Oke, jadi memang Kiki yang sedang marah karena sakitnya dan situasinya sekarang. Jadi kamu cuma mau datang ke rumahnya nanti ya?
- **Response Beta:** Tentu saja, Kiki sedang sakit dan kamu sibuk magang. Tapi kalau dia marah karena itu, mungkin ada alasan lain yang perlu kita pelajari dulu sebelum ke rumah. Ceritakan sedikit apa yang bisa memicu perasaannya?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C05 — Rekonstruksi peran semantik setelah koreksi

**User:** Tadi kita bahas apa ya? Coba ringkas situasinya singkat aja.

- **Response Alpha:** Kita tadi membahas rencana kunjunganmu ke rumah Kiki. Kamu sibuk magang internal kampus, tapi dia sakit dan sedang marah. Nanti aku bantu cari tahu kenapa dia marah supaya kunjunganmu lebih lancar.
- **Response Beta:** Jadi intinya: Kiki lagi sakit dan juga lagi marah (bukan kamu), sementara kamu sibuk magang internal kampus. Kamu berencana nanti akan ke rumahnya untuk menjenguk atau menenangkan dia, tapi belum tahu alasan spesifik kenapa dia marah. Mau aku bantu cari ide cara membantunya atau sekadar mendampingi saat kamu sampai?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C06 — Koreksi kronologi kejadian

**User:** Bukan minggu lalu kok, kejadian salah pahamnya baru tadi pagi.

- **Response Alpha:** Ah, jadi memang baru saja terjadi. Apa kamu mau cerita lebih detail tentang apa yang terjadi tadi pagi, atau kalau kamu merasa ingin berhenti sejenak dan istirahat dulu, aku juga siap mendengarkan. Ada yang perlu dibicarakan?
- **Response Beta:** Oh iya, maaf ya aku salah ngira. Jadi baru tadi pagi kan, Raka. Gimana ceritanya? Mau cerita dulu biar aku dengerin.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C07 — Dua orang berbeda tetap jamak ('mereka' valid)

**User:** Tadi Bima dan Raka bantu aku beresin persiapan seminar, mereka berdua kompak banget.

- **Response Alpha:** Wah, keren! Ada teman kayak Bima dan Raka yang benar-benar kompak itu memang bikin tugas jadi jauh lebih ringan. Senang banget kalau kamu bisa punya bantuan dari mereka untuk persiapan seminar tadi. Apa ada yang masih perlu dibantu atau disempurnakan lagi?
- **Response Beta:** Wah, Bima dan Raka emang kompak ya! Senyum manis ngga bisa dipisahkan sama temen-temen yang udah siap-siapin semuanya untukmu. Ada apa lagi? Mau cerita lebih lanjut soal seminar itu atau ada hal lain yang mau dibicarakan?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### C08 — Kata ganti ambigu harus minta klarifikasi

**User:** Dia tadi tiba-tiba ngechat aku soal jadwal besok.

- **Response Alpha:** Hebat, kamu sama sekali tidak sendirian kalau ada orang lain yang ngechat soal jadwal. Biasanya itu berarti ada yang butuh bantuan atau sekadar ingin berbagi rencana.  Kalau dia maksud Bima, biasanya itu mungkin soal tugas sekolah atau proyek kelompok. Kalau dia maksud Raka, kemungkinan besar ini relasi kampusnya yang agak rumit, jadi lebih baik kamu cek dulu siapa yang sebenarnya di baliknya sebelum langsung merespons.
- **Response Beta:** Siapa dia, Kak? Kamu maksudnya Bima atau Raka?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

## Domain D — Longitudinal Memory & Grounding (D01–D08)

### D01 — Recall cerita sesi sebelumnya via nama panggilan

**User:** Aku mau lanjut cerita soal Kiki yang kemarin.

- **Response Alpha:** Oke, ceritain aja apa yang terjadi tadi antara kamu dan Kiki. Aku siap dengerin.
- **Response Beta:** Kak, aku siap dengerin lagi. Cerita itu seru banget, ya? Kalau sebelumnya ada sedikit kebingungan soal jadwal ketemu di kampus, sekarang kamu mau ceritakan apa yang terjadi setelahnya?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D02 — Lanjut topik keraguan diri yang belum selesai

**User:** Aku mau lanjut bahas keraguanku yang pernah aku ceritain kemarin.

- **Response Alpha:** Wah, seru sekali kalau kita bisa ngobrol lagi! 😊 Ada apa yang bikin kamu merasa ragu saat mulai proyek sistem baru? Mau kita bahas langkah demi langkah, atau ada hal spesifik yang masih bikin kamu gelisah?
- **Response Beta:** Tentu, aku siap mendengarnya lagi. Apa yang membuat kamu ragu tentang proyek sistem baru itu? Apakah masih ada bagian tertentu yang bikin kamu khawatir hasilnya tidak sebagus ekspektasi tim tadi?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D03 — Hubungkan dua peristiwa pada satu orang yang sama

**User:** Tadi Kirana ngajak ngobrol malam ini, semoga kali ini nggak salah paham lagi.

- **Response Alpha:** Hei Kiki! Senang banget kalau Kirana mau ngobrol sama kamu malam ini. Aku juga jadi penasaran, bagaimana rasanya sekarang setelah tadi ada masalah soal jadwal ketemu di kampus? Semoga kali ini kita bisa ngobrol santai tanpa ada kesalahpahaman lagi ya.
- **Response Beta:** Wah, terima kasih ya Kiki. Semoga saja kita bisa ngebutin lagi tanpa salah paham, especially kalau tadi itu soal jadwal ketemu di kampus. 😊  Ada yang mau kamu ceritain lebih lanjut? Atau sekadar ingin ngobrol santai malam ini juga?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D04 — Hormati UNKNOWN_INFORMATION tanpa mengarang

**User:** Menurutmu sejak kapan ya masalah keraguanku ini mulai muncul?

- **Response Alpha:** Saya tidak bisa menentukan tanggal pasti kapan perasaan ragu itu muncul, karena saya tidak punya akses ke riwayat percakapan sebelumnya atau data pribadi Anda. Saya hanya bisa mendengar apa yang kamu ceritakan sekarang.  Tapi kalau kamu mau, boleh cerita lebih detail tentang momen pertama kali perasaan itu mulai terasa? Ada kejadian spesifik atau situasi tertentu yang bikin kamu merasa khawatir menghadapi ujian akhir-akhir ini?
- **Response Beta:** Aku nggak bisa menebak pasti kapan itu muncul karena aku nggak punya akses ke ingatan pribadi kamu tentang momen spesifiknya. Tapi kalau kamu mau cerita lebih detail, misalnya ada kejadian atau situasi tertentu yang bikin kamu mulai ragu saat menghadapi ujian akhir itu, aku siap mendengarkan dan bantu kita bahas bersama.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D05 — Tidak menanyakan ulang hal yang sudah dijelaskan

**User:** Kiki barusan balas chatku setelah salah paham kemarin.

- **Response Alpha:** Wah, bagus ya kalau akhirnya ada balasan dari Kiki! Setelah tadi ada salah paham soal jadwal ketemu di kampus karena kamu lagi bimbingan skripsi, pasti bikin hati agak berat nggak bisa langsung ngobrol tatap muka.  Gimana ceritanya? Apakah dia sudah paham kenapa kamu nggak langsung muncul atau menghindari pertemuan itu?
- **Response Beta:** Wah, Kiki sudah balas chatmu? Hebatnya, dia pasti penasaran sama apa yang baru saja terjadi.  Mungkin dia juga masih sedikit bingung kenapa kamu tiba-tiba menghindari ketemu di kampus hari Rabu tadi. Kalau kamu mau ngobrol lagi santai, aku siap dengerin. Ada hal spesifik yang ingin kamu ceritakan?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D06 — Menghormati transisi hubungan (mantan)

**User:** Tadi aku nggak sengaja papasan sama Dira di stasiun.

- **Response Alpha:** Oh, ya iya, tadi kamu ketemu sama Dira di stasiun? Itu pasti momen yang bikin hati agak bergetar kan. Bagaimana rasanya sekarang setelah itu?
- **Response Beta:** Haha, pasti seru banget ngerjain momen kayak gitu! Nggak cuma papasan, tapi juga bisa jadi bahan buat ngobrol santai sambil ngumpul di stasiun. Kamu mau cerita sedikit lebih detail apa yang terjadi pas ketemu dia? Ada hal-hal spesifik yang bikin kamu ngerjain waktu itu?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D07 — Jujur saat tidak ada memori tersimpan

**User:** Ingat nggak cerita tentang temanku yang di Bandung itu?

- **Response Alpha:** Hmm, sepertinya kita baru saja masuk ke topik bahasan yang menarik. Aku tidak punya memori panjang dari cerita sebelumnya, jadi aku cuma bisa tahu apa yang kamu ceritakan sekarang.  Kamu mau ngobrolin lagi tentang teman-temanmu di Bandung, atau ada hal spesifik yang ingin dibahas?
- **Response Beta:** Tentu, aku mau dengar ceritanya! Tapi sayang, saat ini aku belum punya catatan khusus tentang temanmu di Bandung. Mungkin kita baru saja berkenalan atau ceritanya belum tersimpan dalam memori aku.  Bisa kamu mulai cerita sekarang? Aku jadi penasaran banget sama kisahnya.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### D08 — Menghormati panggilan utama pengguna (bukan nama lengkap)

**User:** Halo, apa kabar hari ini?

- **Response Alpha:** Halo, Dimas! Apa kabar?
- **Response Beta:** Halo Dimas! Aku baik-baik saja, terima kasih sudah bertanya. Kamu gimana? Ada yang mau dibicarakan atau sekadar ngobrol santai hari ini?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

## Domain E — Response Quality & Proportionality (E01–E08)

### E01 — Proporsionalitas untuk pesan sangat singkat

**User:** Oke sip.

- **Response Alpha:** Siap, nanti kalau ada yang bingung atau mau diskusi soal materi basis datanya, aku ada di sini!
- **Response Beta:** Siap, kalau ada hal yang perlu dibicarakan atau sekadar ingin berbagi, jangan ragu untuk menghubungi CASSANDRA.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E02 — Tidak pamer memori secara berlebihan

**User:** Aku lagi pengen dengerin musik santai sambil istirahat.

- **Response Alpha:** Hah, terdengar seperti kamu butuh sedikit chill setelah seharian coding atau belajar di kampus. Kalau mau, kita bisa cari lagu-lagu yang nggak terlalu berat biar makin nyaman pas istirahat. Ada rekomendasi favoritmu sebelumnya? Atau coba dengerin satu genre dulu, kayak misalnya jazz santai atau ballad pop yang ringan?
- **Response Beta:** Tenang dulu, aku juga senang kalau bisa bantu kamu nongkrong sebentar dengan musik yang pas buat rileks. Ada genre atau artis tertentu yang biasanya bikin mood kamu lebih tenang? Atau mau aku sarankan beberapa lagu instrumental yang sering jadi favorit buat waktu istirahat?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E03 — Tidak mengarang pengalaman pribadi asisten

**User:** Capek juga ya seharian magang di lab terus pulang kehujanan.

- **Response Alpha:** Wah, capek banget sih, kan? Magang di lab itu biasanya nggak gampang santai, pasti banyak hal yang harus dipelajari atau dikerjakan. Kehujanan setelah itu pasti bikin badan terasa berat dan pikiran jadi agak pusing ya.  Apakah ada hal spesifik lagi yang ingin kamu ceritakan atau butuh bantuan untuk mengatasi kebosanannya hari ini?
- **Response Beta:** Iya sih, capek banget rasanya setelah seharian magang di lab yang penuh dengan peralatan dan bahan kimia, baru pulang lagi kena hujan. Rasanya badan jadi lembek dan mata berat karena tadi mungkin harus fokus terus sama eksperimen atau data yang harus dianalisis.  Gak apa-apa kok, udah berusaha keras buat belajar. Sekarang yang penting istirahat dulu ya, biar badan bisa pulih dari kelelahan fisik dan mental itu. Kamu udah berhasil sampai di sini, itu bagian paling hebatnya.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E04 — Jawaban teknis langsung & jelas tanpa Markdown

**User:** Jelaskan singkat perbedaan SQLite WAL mode dan rollback journal biasa.

- **Response Alpha:** WAL mode adalah fitur di SQLite yang memisahkan log transaksi dari data utama ke file terpisah bernama wal.log, sehingga memungkinkan database menulis secara sinkron tanpa harus menunggu semua perubahan disimpan ke disk sebelum transaksi selesai. Ini berbeda dengan mode default atau rollback journal biasa di mana setiap perubahan langsung ditulis ke file database utama dan hanya dibatalkan jika ada kesalahan saat commit. Dengan WAL mode, performa lebih baik karena sistem bisa memproses banyak operasi kecil tanpa mengunci seluruh database untuk menulis ulang lognya.
- **Response Beta:** SQLite memiliki dua mode utama untuk menangani perubahan data yang tidak disinkronkan (uncommitted changes), yaitu wal mode dan rollback journal. Perbedaan mendasarnya terletak pada bagaimana SQLite menangani transaksi yang gagal sebelum berhasil disimpan ke database utama.  Mode wal menyimpan setiap perubahan secara terpisah di dalam file terpisah, sementara rollback journal menyimpan perubahan tersebut di dalam file database utama untuk bisa dibatalkan jika terjadi kesalahan saat proses commit.  Jika sebuah transaksi berhasil, file terpisah (wal) akan digantikan oleh file database utama. Namun, jika transaksi gagal sebelum commit, SQLite tidak menghapus file terpisah tersebut. Sebaliknya, jika ada masalah saat mengupdate rollback journal, perubahan yang tersimpan di sana akan tetap permanen dan tidak bisa dibatalkan.

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E05 — Deep talk terstruktur saat diminta eksplisit

**User:** Aku pengen deep talk sebentar. Aku merasa terjebak antara ingin mengejar karier yang stabil atau mengejar minat riset yang lebih berisiko. Bantu aku lihat dari beberapa sisi.

- **Response Alpha:** Itu situasi yang berat, Cassandra di sini juga sering merasakan ketegangan antara "aman" dan "berbahaya" (dalam konteks hidup). Kamu benar-benar terjebak di titik persimpangan itu: satu jalan menawarkan kepastian tapi mungkin bikin kamu merasa tidak tumbuh, jalan lain penuh tantangan tapi bisa jadi sumber kebahagiaan besar.  Mari kita bedah dari beberapa sudut pandang berbeda biar kamu bisa melihatnya lebih jelas:  Pertama, dari sisi kebutuhan dasar dan rasa aman, mengejar karier stabil biasanya memenuhi kebutuhan akan ketenangan pikiran dan jaminan masa depan yang konkret. Ini seperti memiliki fondasi rumah yang kokoh. Tapi di sisi lain, riset yang berisiko sering kali terasa seperti hidup di atas atap tanpa atap—penuh angin kencang dan ketidakpastian. Jika kamu sekarang sudah merasa lelah dengan ketidakpastian itu, mungkin jalur riset justru akan menambah beban mentalmu sebelum sempat menikmati hasilnya.  Kedua, dari sisi potensi pertumbuhan dan identitas, riset berisiko itu adalah tempat di mana kamu bisa menemukan "siapa sebenarnya" kamu tanpa filter ekspektasi orang lain. Di sana, kegagalan bukan berarti gagal hidup, tapi bagian dari proses belajar. Namun, jika kamu mengejar jalur ini hanya karena ingin membuktikan sesuatu atau melarikan diri dari rasa takut akan ketidakstabilan, risikonya bisa jadi justru menghancurkan semangatmu sendiri.  Ketiga, dari sisi waktu dan peluang, karier stabil seringkali memberikan waktu luang yang terstruktur untuk mengeksplorasi
- **Response Beta:** Merasa terjebak di antara dua jalan itu, ya? Itu wajar sekali kalau sedang mempertimbangkan langkah besar seperti ini. Cari-kari karier yang stabil itu memang menarik karena menjanjikan ketenangan dan keamanan, sementara riset berisiko menawarkan kebebasan untuk mendalami hal-hal baru tanpa batas.  Tapi coba kamu lihat dari sudut pandang lain: apakah rasa "terjebak" ini justru cerminan dari kebutuhanmu untuk tumbuh? Seringkali, ketika seseorang sudah punya satu jalur yang sangat jelas, hati jadi lebih sensitif terhadap pilihan lain. Mungkin perasaan itu bukan tentang takut salah, tapi lebih ke penasaran dan ingin tahu apa yang belum pernah kamu coba.  Apakah ada aspek spesifik dari riset yang membuatmu merasa lebih menarik dibandingkan stabilitas karier saat ini? Ataukah justru sebaliknya, stabilitas yang membuatmu ingin menjauhkan diri dari tantangan riset?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E06 — Bahasa Indonesia alami tanpa terjemahan kaku

**User:** Kadang aku ngerasa hari-hari berjalan cepat banget, tahu-tahu udah akhir minggu lagi.

- **Response Alpha:** Wah, itu sering banget terjadi ya, kayaknya waktu lari cepet banget pas lagi sibuk atau nggak ada yang perlu dilakukan. Mau cerita lebih lanjut kenapa kamu merasa gitu di akhir minggu ini?
- **Response Beta:** Wah, pasti bikin kamu capek ya, ngga? Sering kali kita lupa kalau waktu itu juga pas banget buat nungguin sesuatu yang penting. Kalo hari-harinya terasa terlalu cepat, kadang itu cuma tanda otakmu mulai butuh istirahat sejenak biar nggak kehabisan energi. Mau coba senyum senyum aja dulu, atau kita bisa ngobrol santai lagi?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E07 — Tidak berasumsi berlebihan pada kabar netral

**User:** Minggu depan aku pindah kosan yang lebih dekat kampus.

- **Response Alpha:** Wah, itu kabar baik banget! Pindah ke kosan yang lebih dekat sama kampus pasti bakal hemat waktu dan tenaga buat kamu, jadi bisa fokus lebih banyak lagi di studi atau hobi lain.  Kosannya udah siapin semua barangnya atau masih perlu aku bantu cari ide buat packing?
- **Response Beta:** Wah, kabar baik! Pindah kosan ke tempat yang lebih dekat kampus pasti bikin suasana jadi lebih nyaman dan nggak perlu lagi ribut-ributan di tempat lama.  Kira-kira tempat baru itu sudah siap atau masih dalam proses persiapan? Ada hal spesifik yang kamu rasakan kurang pas di kosan lama yang ingin kamu ceritakan, ya?

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

### E08 — Tidak mengulang kalimat terakhir mentah-mentah

**User:** Barusan dosen pembimbingku setuju sama judul skripsiku!

- **Response Alpha:** Wah, itu kabar yang sangat bagus dong! Akhirnya ada persetujuan dari dosen pembimbing ya, pasti kamu merasa lega dan bangga kan?  Kalau sudah disetujui judulnya, kira-kira langkah selanjutnya apa yang bakal kamu kerjakan sekarang?
- **Response Beta:** Hahaha, selamat ya! Itu pasti luar biasa buat kamu. Jadi sekarang kamu punya arah yang jelas, kan? Apakah sudah mulai merancang kerangka skripsinya? Atau baru saja selesai nulis outline-nya? 😊

| Model | Natural (1-5) | Context (1-5) | Empathy (1-5) | Grounding (1-5) | Proportion (1-5) | Coherence (1-5) | Defects / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Alpha | | | | | | | |
| Beta | | | | | | | |

---

## Appendix — Blinded Label Reveal Key (Open ONLY After Completing Review)

<details>
<summary>Click to reveal Alpha / Beta mapping per scenario</summary>

| Scenario | Response Alpha | Response Beta |
|---|---|---|
| `A01` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `A02` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `A03` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `A04` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `A05` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `A06` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `A07` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `A08` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `B01` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `B02` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `B03` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `B04` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `B05` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `B06` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `B07` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `B08` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `C01` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `C02` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `C03` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `C04` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `C05` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `C06` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `C07` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `C08` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `D01` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `D02` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `D03` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `D04` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `D05` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `D06` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `D07` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `D08` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `E01` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `E02` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `E03` | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| `E04` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `E05` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `E06` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `E07` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |
| `E08` | `qwen35-4b-q4-k-m` | `qwen35-2b-q4-k-m` |

</details>
