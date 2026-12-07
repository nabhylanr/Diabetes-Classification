# Ringkasan Penelitian

Penelitian ini mencoba memprediksi status gula darah seseorang **tanpa memakai tes gula darah**. Ada tiga status:

- **NGR** (normal glucose regulation): gula darah normal
- **Prediabetes**: gula darah di atas normal, tapi belum diabetes
- **Diabetes**: sudah masuk kategori diabetes, tapi belum terdiagnosis

Idenya, banyak orang sudah punya data seperti umur, berat badan, tekanan darah, dan hasil lab rutin di rekam medisnya. Kalau dari data itu saja kita bisa menebak siapa yang berisiko, orang tersebut bisa diprioritaskan untuk tes gula darah.

Model yang dibandingkan:

| Model | Jenis | Keterangan singkat |
|---|---|---|
| LR (logistic regression) | Model linear | Model statistik klasik, sederhana dan mudah dijelaskan |
| RF (random forest) | Kumpulan pohon keputusan | Banyak pohon keputusan yang hasilnya digabung |
| XGBoost | Boosting | Pohon keputusan dibangun bertahap, tiap pohon memperbaiki kesalahan pohon sebelumnya |
| TabPFN | Foundation model untuk tabel | Transformer yang sudah dilatih pada jutaan dataset sintetis, langsung memprediksi tanpa training ulang |
| CDRS | Skor klinis | Chinese Diabetes Risk Score, skor poin dari umur, jenis kelamin, BMI, lingkar pinggang, tekanan darah, dan riwayat keluarga. Hanya bisa memprediksi diabetes ya/tidak |

### Task (jenis tugas prediksi)

| Kode | Tugas | Kelas |
|---|---|---|
| **t1** | Tiga kelas | NGR, prediabetes, diabetes |
| **t2** | Dua kelas | Diabetes vs bukan diabetes (NGR dan prediabetes digabung) |
| **t3** | Dua kelas | Gula darah abnormal (prediabetes atau diabetes) vs NGR |

t1 adalah task utama. t2 dipakai untuk melihat apakah diabetes saja sudah bisa dideteksi dengan baik, dan supaya bisa dibandingkan dengan CDRS. t3 menjadi satu-satunya task yang bisa dibuat di dataset Chen (lihat bagian 3).

### Pertanyaan penelitian (RQ)

| RQ | Pertanyaan | Yang diubah-ubah |
|---|---|---|
| RQ1 | Bagaimana performa berubah tergantung jenis data klinis yang tersedia? | Jenis fitur (f1, f2, f3) |
| RQ2 | Bagaimana TabPFN dibanding model konvensional dan skor klinis? | Model |
| RQ3 | Bagaimana selisih TabPFN dan model konvensional berubah sesuai jumlah data latih? | Jumlah data latih |

---

## 2. Metrik evaluasi

### AUROC

AUROC mengukur **seberapa baik model mengurutkan orang dari yang paling berisiko ke yang paling tidak berisiko**.

Cara paling mudah memahaminya: ambil satu orang yang diabetes dan satu orang yang tidak, secara acak. AUROC adalah peluang model memberi skor risiko lebih tinggi ke orang yang memang diabetes.

| Nilai AUROC | Artinya |
|---|---|
| 0,5 | Sama saja dengan menebak pakai lempar koin |
| 0,7 | Cukup |
| 0,8 | Baik |
| 0,9 ke atas | Sangat baik |
| 1,0 | Sempurna |

Untuk t1 (tiga kelas) dipakai **macro AUROC**, yaitu AUROC tiap kelas dihitung terpisah (NGR vs lainnya, prediabetes vs lainnya, diabetes vs lainnya) lalu dirata-rata.

AUROC **tidak bergantung pada threshold**. AUROC hanya melihat urutan skor, bukan keputusan akhir.

### F1 macro

F1 mengukur **seberapa tepat keputusan akhir model**, setelah skor diubah menjadi label (NGR/prediabetes/diabetes). F1 menggabungkan dua hal:

- **Precision**: dari semua orang yang ditebak diabetes, berapa yang benar-benar diabetes
- **Recall**: dari semua orang yang benar-benar diabetes, berapa yang berhasil ditemukan

F1 macro menghitung F1 untuk tiap kelas, lalu dirata-rata. Kelas kecil (diabetes) jadi punya bobot yang sama dengan kelas besar (NGR).

### Kenapa AUROC bisa tinggi tapi F1 rendah?

Di penelitian ini, AUROC sekitar 0,7 sampai 0,8, tapi F1 macro hanya sekitar 0,45 sampai 0,53. Ada beberapa alasan:

1. **Skalanya berbeda.** AUROC 0,5 artinya acak, sedangkan F1 macro 0 artinya buruk total. Model "malas" yang selalu menebak NGR di Shanghai mendapat F1 macro sekitar 0,29, karena F1 untuk NGR tinggi (0,86) tapi F1 prediabetes dan diabetes nol. Jadi F1 0,46 sebenarnya jauh di atas tebakan malas.
2. **F1 bergantung pada threshold, AUROC tidak.** Model bisa mengurutkan risiko dengan cukup baik, tapi kalau batas keputusannya salah tempat, banyak orang tetap salah label.
3. **Kelasnya tidak seimbang.** Diabetes hanya 5 sampai 8 persen data. Model jarang memberi skor tinggi ke kelas ini, sehingga dengan aturan biasa (pilih kelas dengan peluang tertinggi, disebut *argmax*) kelas diabetes jarang dipilih.
4. **Prediabetes sangat mirip dengan NGR.** Tanpa data gula darah, kedua kelas ini hampir tidak bisa dibedakan. F1 prediabetes rendah, dan ini menarik F1 macro ke bawah.

Itulah kenapa di penelitian ini **threshold juga dituning** (lihat bagian balancing, strategi i4).

---

## 3. Empat dataset dan karakteristiknya

| | Shanghai | NHANES | Chen / Rich Healthcare | IPDD (Irak) |
|---|---|---|---|---|
| Sumber | Departemen Endokrinologi, RS Shanghai Sixth People's Hospital | Survei kesehatan nasional Amerika Serikat | Pusat medical check-up Rich Healthcare Group, 32 lokasi di 11 kota di Tiongkok (Dryad, 2018) | Laboratorium Medical City Hospital dan pusat diabetes Al-Kindy Teaching Hospital, Baghdad (Mendeley Data, 2020) |
| Jenis populasi | Pasien rumah sakit, satu pusat | Masyarakat umum, multi-etnis | Orang dewasa yang ikut cek kesehatan rutin, umumnya relatif sehat | Pasien rumah sakit, sebagian besar sudah diketahui diabetes dan sebagian sudah diobati |
| Periode | Feb sampai Apr 2012 (sekitar 2 bulan) | 2005 sampai 2016 (11 tahun) | 2010 sampai 2016 (yang dipakai hanya data kunjungan pertama) | Tidak ada tanggal |
| Jumlah peserta | 5.873 | 11.431 | 211.833 | 826 (dari 1.000 baris, 174 baris duplikat dibuang) |
| Task yang bisa dibuat | t1, t2, t3 | t1, t2, t3 | Hanya t3 | t1, t2, t3 |
| Proporsi kelas | NGR 75,7% / prediabetes 19,1% / diabetes 5,2% | 70,1% / 22,0% / 7,9% | Normal 96,6% / IFG 3,4% / diabetes tidak ada | 11,6% / 4,8% / 83,5% |
| Cara split | Temporal (urutan tanggal pemeriksaan) | Temporal (siklus survei) | Per lokasi: kode lokasi 8 ke atas jadi test (8 lokasi), sisanya development (7 lokasi) | Acak bertingkat 70/30, karena tidak ada tanggal maupun lokasi |
| Development set | 4.111 orang (10 Feb sampai 12 Mar 2012) | 7.714 orang (2005 sampai 2012) | 147.290 orang, IFG 3,0% | 578 orang, 67 NGR, 28 prediabetes, 483 diabetes |
| Test set | 1.762 orang (12 Mar sampai 7 Apr 2012), hanya 69 diabetes | 3.717 orang (2013 sampai 2016), 275 diabetes | 64.543 orang, IFG 4,2% | 248 orang, 29 NGR, 12 prediabetes, 207 diabetes |
| Perubahan proporsi dev ke test | Berubah cukup banyak (diabetes 5,8% jadi 3,9%) | Stabil (diabetes 8,2% jadi 7,4%) | IFG naik dari 3,0% ke 4,2% | Sama persis (karena split acak bertingkat) |
| Jumlah fitur f1 / f2 / f3 | 42 / 93 / 98 | 30 / 72 / 74 | 10 / 18 / tidak ada | 3 / 10 / tidak ada |
| Label | Aturan WHO 1999 dari FPG dan 2h-PG | Sama | Hanya FPG awal: IFG kalau FPG 6,1 sampai 6,9 mmol/L. Tidak ada OGTT | Kelas bawaan dataset (N, P, Y). N dan P ditentukan dari HbA1c |

### Perbedaan profil antar kelas

Angka di tabel ini adalah median per kelas dari seluruh data (development dan test digabung). Urutannya NGR / prediabetes / diabetes. Di Chen hanya ada dua kelas, normal / IFG.

| Median per kelas | Shanghai | NHANES | Chen | IPDD |
|---|---|---|---|---|
| Umur (tahun) | 38 / 43 / 47 | 40 / 55 / 63 | 38 / 53 | 44 / 47,5 / 55 |
| BMI (kg/m²) | 21,7 / 22,6 / 23,1 | 26,6 / 29,1 / 29,6 | 22,9 / 25,4 | 22 / 24 / 30 |
| Trigliserida (mmol/L) | 1,32 / 1,50 / 1,69 | 1,03 / 1,34 / 1,58 | 1,05 / 1,64 | 1,40 / 1,85 / 2,10 |
| Lingkar pinggang (cm) | 73 / 76 / 79 | 93 / 101 / 105 | Tidak diukur | Tidak diukur |
| GGT (U/L) | 24 / 34 / 61 | 18 / 22 / 27 | Tidak diukur | Tidak diukur |
| HbA1c (%) | 5,5 / 5,6 / 5,9 | 5,3 / 5,6 / 6,0 | Tidak diukur | Dipakai untuk membuat label, jadi tidak boleh jadi fitur |
| Laki-laki (%) | 43,6 / 52,5 / 69,5 | 48,3 / 54,3 / 53,9 | 54,3 / 70,8 | 39,6 / 67,5 / 57,7 |

Yang terlihat dari tabel ini:

- Di **NHANES**, orang dengan prediabetes dan diabetes jauh lebih tua dan lebih besar badannya dibanding NGR. Perbedaan antar kelas jelas, jadi sinyalnya lebih mudah ditangkap model.
- Di **Shanghai**, umur, BMI, dan lingkar pinggang antar kelas hanya beda sedikit. Yang beda tajam justru GGT (enzim hati). Prediabetes di Shanghai hampir tidak bisa dibedakan dari NGR.
- Di **Chen**, orang dengan IFG mediannya 15 tahun lebih tua, BMI-nya lebih tinggi, dan trigliseridanya lebih tinggi daripada orang normal. Bedanya cukup jelas. Tapi IFG hanya sekitar 3% dari data, jadi kelasnya sangat timpang.
- Di **IPDD**, BMI diabetes (median 30) jauh di atas NGR (22). Hanya dengan BMI saja, AUROC diabetes vs bukan diabetes sudah 0,943, dan dengan umur saja 0,903. Ini bukan tanda bocor dari kolom tersembunyi. Ini karena kelas diabetes diambil dari pasien klinik diabetes, sedangkan kelas NGR orang yang badannya jauh lebih kurus. Jadi IPDD lebih mirip data kasus-kontrol daripada data skrining, dan AUROC-nya nanti kemungkinan besar sangat tinggi.

### Hal yang perlu diperhatikan di Chen dan IPDD

**Chen.** Orang yang sudah diabetes di kunjungan pertama sudah dibuang dari kohort aslinya, dan tidak ada OGTT. Karena itu hanya t3 yang bisa dibuat, yaitu IFG (FPG 6,1 sampai 6,9 mmol/L) vs normal, dari data kunjungan pertama. Jadi Chen tetap memprediksi status saat ini, sama seperti Shanghai dan NHANES, tapi yang dideteksi hanya IFG. Orang yang hanya punya toleransi glukosa terganggu (ketahuan dari 2h-PG) masuk ke kelas normal karena OGTT tidak ada. Data development-nya 147.290 orang, terlalu lama untuk protokol cross-validation 5-fold × 3 dengan TabPFN (perkiraan sekitar 26 hari). Karena itu Chen memakai tahap yang sama dengan dataset lain, tapi hanya dengan satu validation fold, dan TabPFN dijalankan sebagai ensemble partisi (bagian 12).

**IPDD.** Ada tiga hal yang perlu diperhatikan:
1. Kelasnya terbalik. Diabetes adalah kelas mayoritas (83,5%), sedangkan prediabetes hanya 40 orang. Di test set hanya ada 12 prediabetes, jadi metrik untuk kelas ini sangat tidak stabil.
2. Labelnya tidak sepenuhnya mengikuti satu aturan. 761 dari 826 orang cocok dengan aturan HbA1c (di bawah 5,7 / 5,7 sampai 6,4 / minimal 6,5), tapi 65 orang di kelas diabetes punya HbA1c di bawah 6,5%. Kemungkinan besar mereka pasien yang sudah diobati.
3. Split-nya acak, jadi IPDD hanya validasi internal. Hasilnya tidak bisa dibandingkan langsung dengan split temporal atau split per lokasi di dataset lain.

### Data lab rutin (f2) itu apa saja?

Lab rutin adalah tes darah dan urin yang biasa dilakukan saat cek kesehatan, **selain tes gula darah**.

| Kelompok | Contoh di Shanghai | Contoh di NHANES | Contoh di Chen | Contoh di IPDD |
|---|---|---|---|---|
| Fungsi hati | ALT, AST, GGT, ALP, bilirubin, protein total, albumin, FIB-4 | ALT, AST, GGT, ALP, LDH, bilirubin, protein total, albumin, globulin | Hanya ALT dan AST | Tidak ada |
| Lemak darah | Kolesterol total, trigliserida, HDL, LDL | Sama | Sama | Sama, ditambah VLDL |
| Fungsi ginjal | BUN, kreatinin, asam urat, eGFR | BUN, kreatinin, asam urat | BUN, kreatinin | Urea, kreatinin |
| Urin | Albumin urin, kreatinin urin, rasio albumin-kreatinin | Sama | Tidak ada | Tidak ada |
| Darah lengkap | Leukosit, eritrosit, hemoglobin, hematokrit, trombosit, neutrofil, limfosit, dan lain-lain | Sama | Tidak ada | Tidak ada |
| Lainnya | Penanda hepatitis (HBsAg, anti-HCV) | Elektrolit (natrium, kalium, klorida, bikarbonat), kalsium, fosfor, zat besi, CPK | Tidak ada | Tidak ada |

Chen dan IPDD punya panel lab yang jauh lebih sempit, kira-kira hanya lemak darah dan fungsi ginjal, ditambah ALT dan AST di Chen. Di Chen banyak nilai yang kosong di development set: status merokok dan minum alkohol 76,3%, AST 55,6%, HDL 42,6%, LDL 42,4%, BUN 9,6%. Kolom yang kosong lebih dari 50% dibuang saat preprocessing data latih, jadi merokok, alkohol, dan AST praktis tidak dipakai (f1 / f2 yang masuk model 8 / 15 kolom, bukan 10 / 18). Di IPDD tidak ada nilai kosong sama sekali.

### Feature setting

| Kode | Isi | Shanghai | NHANES | Chen | IPDD |
|---|---|---|---|---|---|
| **f1** | Data non-lab | Umur, jenis kelamin, berat, tinggi, BMI, lingkar pinggang dan pinggul, lemak tubuh, tekanan darah, detak jantung, merokok, alkohol, teh, riwayat penyakit, riwayat diabetes keluarga | Mirip, ditambah ras dan rasio pendapatan | Umur, jenis kelamin, tinggi, berat, BMI, tekanan darah sistolik dan diastolik, merokok, alkohol, riwayat diabetes keluarga | Hanya umur, jenis kelamin, BMI |
| **f2** | f1 + lab rutin | Lihat tabel lab rutin di atas | Lihat tabel lab rutin di atas | Lihat tabel lab rutin di atas | Lihat tabel lab rutin di atas |
| **f3** | f2 + tes glikemik non-puasa | HbA1c, HPLC-HbA1c, glycated albumin, insulin puasa, C-peptide puasa | Hanya HbA1c dan insulin puasa | Tidak ada, karena tidak ada tes glikemik selain FPG | Tidak ada, karena HbA1c dipakai untuk membuat label |

f3 sudah memakai tes yang berhubungan dengan gula darah, jadi f3 **bukan lagi skrining tanpa glukosa**. f3 dipakai sebagai pembanding: seberapa besar tambahan informasi kalau satu tes glikemik tersedia. Di Chen dan IPDD hanya f1 dan f2 yang bisa dibandingkan.

CDRS tidak dijalankan di Chen maupun IPDD, karena keduanya tidak punya lingkar pinggang. IPDD juga tidak punya tekanan darah.

---

## 4. Pembersihan kebocoran label (leakage)

Label dibuat dari aturan WHO 1999:
- **Diabetes**: FPG minimal 7,0 mmol/L atau 2h-PG minimal 11,1 mmol/L
- **Prediabetes**: FPG 6,1 sampai 6,9 mmol/L atau 2h-PG 7,8 sampai 11,0 mmol/L

Kalau FPG dan 2h-PG ikut dimasukkan sebagai fitur, model hanya akan menghafal aturan ini. Buktinya, di Shanghai AUROC t1 melonjak dari 0,719 ke 0,956 (LR) dan ke 1,000 (XGBoost). Karena itu semua kolom yang membentuk label atau dihitung dari glukosa dibuang.

Shanghai juga punya **dua kolom tersembunyi** yang ternyata turunan label:

| Kolom | Ternyata isinya | Efek kalau dipakai |
|---|---|---|
| `VAR00001` | Bernilai 9 hanya kalau FPG minimal 6,1 mmol/L | AUROC naik sekitar 0,11 |
| `ThalussemiaAND` | Gabungan MCV rendah dan glukosa abnormal | AUROC naik sekitar 0,10 |

Kalau kedua kolom ini tidak dibuang, hasil penelitian akan tampak bagus padahal sebenarnya bocor. NHANES tidak punya masalah ini, karena semua kolomnya berasal dari file survei yang punya dokumentasi resmi.

Di Chen, label dibuat dari FPG kunjungan pertama, jadi kolom itu dibuang. Kolom hasil follow-up juga dibuang semua (FPG kunjungan terakhir, diagnosis diabetes saat follow-up, status sensor, dan lama follow-up), karena isinya kejadian setelah pemeriksaan pertama.

Di IPDD, HbA1c dibuang karena kelas NGR dan prediabetes ditentukan dari HbA1c. Pengecekan per fitur di data development tidak menemukan kolom tersembunyi, tapi BMI dan umur masing-masing sudah memberi AUROC di atas 0,9 untuk t2. Penyebabnya adalah cara pasien dikumpulkan (lihat bagian 3), bukan kebocoran label.

---

## 5. Alur proses

1. **Split.** Shanghai dan NHANES dipisah berdasarkan waktu: data lama untuk development, data baru untuk test. Chen dipisah per lokasi pemeriksaan, dan IPDD dipisah acak 70/30. Test set dikunci dan baru dipakai di akhir.
2. **Cross-validation di development set.** Stratified 5-fold, diulang 3 kali, jadi ada 15 fold. Di Chen hanya fold pertama yang dipakai (bagian 12).
3. **Preprocessing per fold.** Semua langkah yang belajar dari data (membuang kolom, transformasi, imputasi nilai kosong) hanya dihitung dari training fold, supaya tidak bocor ke validation fold.
4. **Feature setting** (f1, f2, f3).
5. **Balancing** (strategi penanganan kelas tidak seimbang).
6. **Tuning hyperparameter.**
7. **Model final** dilatih ulang di seluruh development set, lalu dievaluasi **sekali** di test set.
8. **Learning curve** (ukuran data) dan **SHAP** (interpretasi; SHAP hanya di Shanghai).

---

## 6. Tahap 1: Feature setting (RQ1)

Bagian 6 sampai 11 baru berisi hasil Shanghai dan NHANES. Hasil Chen ada di bagian 12. Hasil IPDD belum ditulis di sini.

Setelan: model default, tanpa balancing. Angka adalah macro AUROC t1 di development set.

| Model | Shanghai f1 | Shanghai f2 | Shanghai f3 | NHANES f1 | NHANES f2 | NHANES f3 |
|---|---|---|---|---|---|---|
| LR | 0,695 | 0,719 | 0,752 | 0,775 | 0,801 | 0,836 |
| RF | 0,683 | 0,722 | 0,750 | 0,763 | 0,789 | 0,825 |
| XGBoost | 0,660 | 0,716 | 0,746 | 0,740 | 0,776 | 0,817 |
| TabPFN | **0,712** | **0,750** | **0,785** | **0,779** | **0,808** | **0,846** |

**Yang terlihat:**
- Semua model naik dari f1 ke f2 ke f3, di kedua dataset dan kedua task. Polanya sama untuk semua model.
- TabPFN selalu paling tinggi di setiap setting.
- NHANES secara umum punya AUROC lebih tinggi daripada Shanghai, karena perbedaan profil antar kelasnya lebih jelas (lihat tabel median di bagian 3).

**Kenapa di Shanghai model pohon lebih diuntungkan oleh f2?**
Di Shanghai, LR hanya naik 0,024 dari f1 ke f2 dan tidak signifikan. RF, XGBoost, dan TabPFN naik 0,038 sampai 0,056. Kemungkinan karena GGT di Shanghai naik sangat tajam dan tidak merata antar kelas (24, 34, 61). Pola seperti ini lebih mudah ditangkap model fleksibel daripada model linear. Di NHANES, GGT naik landai (18, 22, 27), dan semua model naik dengan besar yang mirip.

**Bagaimana dibanding CDRS (t2)?**
Dengan f1, beberapa model tidak lebih baik dari CDRS. Dengan f2, semua model di atas CDRS. Jadi keunggulan atas skor klinis datang dari data lab.

---

## 7. Tahap 2: Balancing (penanganan kelas tidak seimbang)

### Strategi yang diuji

| Kode | Strategi | Cara kerja | Alat |
|---|---|---|---|
| **i0** | Tanpa penanganan | Data dipakai apa adanya | |
| **i1** | Oversampling | Baris kelas kecil (prediabetes, diabetes) **diduplikasi secara acak** sampai jumlahnya setara kelas besar | `RandomOverSampler` dari library imbalanced-learn |
| **i2** | Undersampling | Baris kelas besar (NGR) **dibuang secara acak** sampai jumlahnya setara kelas kecil | `RandomUnderSampler` dari imbalanced-learn |
| **i3** | Class weight | Data tidak diubah, tapi kesalahan di kelas kecil diberi "hukuman" lebih besar saat training | `class_weight="balanced"` (LR, RF), `sample_weight` (XGBoost) |
| **i4** | Threshold tuning | Model tidak diubah. Yang diubah adalah aturan keputusan, yaitu batas (t2) atau bobot per kelas (t1), dipilih di validation fold supaya F1 macro maksimal | |

Resampling (i1, i2) hanya dilakukan di training fold, tidak pernah di validation atau test.

**Kenapa tidak pakai SMOTE?** SMOTE membuat data sintetis baru dengan interpolasi, tapi tidak bisa jalan kalau ada nilai kosong. XGBoost dan TabPFN dibiarkan menerima nilai kosong (mereka bisa menanganinya sendiri), jadi SMOTE tidak cocok. Karena itu oversampling dilakukan dengan duplikasi acak.

**Kenapa TabPFN tidak punya i3?** TabPFN tidak punya opsi class weight. Untuk TabPFN, i4 (threshold tuning) adalah pengganti cost-sensitive learning.

### Hasil di Shanghai (t1, f2, model default)

| Model | AUROC i0 | i1 | i2 | i3 | F1 i0 | i1 | i2 | i3 | F1 i4 |
|---|---|---|---|---|---|---|---|---|---|
| LR | 0,719 | 0,684 | 0,661 | 0,686 | 0,412 | 0,414 | 0,397 | 0,419 | **0,467** |
| RF | 0,722 | 0,725 | 0,688 | 0,724 | 0,324 | 0,331 | 0,406 | 0,428 | **0,454** |
| XGBoost | 0,716 | 0,709 | 0,671 | 0,701 | 0,402 | 0,423 | 0,396 | 0,432 | **0,455** |
| TabPFN | 0,750 | 0,739 | 0,704 | tidak ada | 0,398 | 0,381 | 0,428 | tidak ada | **0,497** |

F1 i0 sampai i3 dihitung dengan aturan argmax (pilih kelas dengan peluang tertinggi). F1 i4 adalah hasil setelah threshold dituning. i4 tidak mengubah model, jadi AUROC-nya sama dengan i0.

### Hasil di NHANES (t1, f2, model default)

| Model | AUROC i0 | AUROC i3 | F1 i0 (argmax) | F1 i3 (argmax) | F1 i0 (threshold dituning) | F1 i3 (threshold dituning) |
|---|---|---|---|---|---|---|
| LR | 0,801 | 0,781 | 0,462 | 0,498 | 0,520 | 0,522 |
| RF | 0,789 | 0,787 | 0,355 | 0,482 | 0,503 | 0,511 |
| XGBoost | 0,776 | 0,770 | 0,441 | 0,477 | 0,493 | 0,495 |
| TabPFN | 0,808 | tidak ada | 0,463 | tidak ada | 0,534 | tidak ada |

### Kenapa NHANES hanya membandingkan i0 dan i3?

Di notebook `09_nhanes`, tahap balancing (stage 4) memang tidak diulang secara lengkap. Strategi tiap model dipilih antara i0 dan i3 saja, dari run yang sudah ada di tahap feature setting, dan TabPFN langsung memakai i0. Alasannya tidak ditulis eksplisit di notebook. Kemungkinan besar karena di Shanghai, i1 dan i2 tidak pernah menaikkan AUROC dan i2 selalu paling buruk, sehingga mengulangnya di NHANES dianggap tidak sepadan dengan waktu komputasinya. Kalau reviewer bertanya, alasan ini perlu ditulis eksplisit di metodologi.

### Strategi terpilih per model

Dipilih berdasarkan F1 macro tertinggi di development set.

| Model | Shanghai t1 | Shanghai t2 | NHANES t1 | NHANES t2 |
|---|---|---|---|---|
| LR | i0 | i0 | i3 | i0 |
| RF | i1 | i0 | i3 | i0 |
| XGBoost | i0 | i1 | i3 | i0 |
| TabPFN | i0 | i0 | i0 | i0 |

### Kesimpulan balancing

- **Balancing tidak menaikkan AUROC.** Undersampling malah menurunkan AUROC di semua model, karena banyak data NGR dibuang.
- **Kenaikan F1 terbesar datang dari threshold (i4)**, bukan dari resampling. Ini sesuai dengan studi van den Goorbergh dkk. (2022) yang menemukan koreksi imbalance tidak memperbaiki diskriminasi dan hasilnya bisa disamai dengan menggeser threshold.
- Di NHANES, class weight malah menurunkan AUROC LR sebesar 0,017.
- **TabPFN paling baik tanpa balancing** di kedua dataset.

---

## 8. Tahap 3: Tuning hyperparameter

Tuning memakai Optuna dengan inner 3-fold CV. Yang dioptimalkan adalah log loss (seberapa baik peluang yang diberikan model), bukan F1. Threshold baru dipilih setelah tuning selesai.

Angka berikut untuk t1, f2, masing-masing dengan strategi balancing terbaiknya.

| Model | Shanghai AUROC default | Shanghai AUROC tuned | Shanghai F1 default | Shanghai F1 tuned | NHANES AUROC default | NHANES AUROC tuned | NHANES F1 default | NHANES F1 tuned |
|---|---|---|---|---|---|---|---|---|
| LR | 0,719 | 0,730 | 0,467 | 0,470 | 0,781 | 0,784 | 0,522 | 0,524 |
| RF | 0,725 | 0,726 | 0,464 | 0,457 | 0,787 | 0,784 | 0,511 | 0,509 |
| XGBoost | 0,716 | **0,736** | 0,455 | 0,467 | 0,770 | **0,787** | 0,495 | 0,505 |
| TabPFN | 0,750 | 0,749 | 0,497 | 0,498 | 0,808 | 0,809 | 0,534 | 0,531 |

**Yang terlihat:**
- Tuning hanya memberi kenaikan berarti untuk **XGBoost** (sekitar 0,02 AUROC di kedua dataset).
- RF hampir tidak berubah. Ini sesuai dengan studi Probst dkk. (2019) yang menemukan random forest kurang sensitif terhadap tuning.
- **TabPFN tidak berubah sama sekali.** Setelan default-nya sudah optimal.

### Rangkuman tahap 2 dan 3

Kalau dibandingkan dengan model "polos" (default, tanpa balancing, keputusan argmax):
- **Threshold** menaikkan F1 macro sebesar 0,053 sampai 0,130 (Shanghai) dan 0,052 sampai 0,148 (NHANES).
- **Tuning dan balancing** hanya menambah paling banyak 0,012 F1 di atas itu.
- **AUROC** berubah paling banyak 0,020.

Jadi untuk data seperti ini, **memilih threshold jauh lebih penting daripada resampling atau tuning.**

---

## 9. Tahap 4: Evaluasi akhir di test set (RQ2)

Konfigurasi terbaik tiap model dilatih ulang di seluruh development set, lalu diuji di test set.

### t1 (tiga kelas)

| Model | Shanghai AUROC | Shanghai F1 macro | NHANES AUROC | NHANES F1 macro |
|---|---|---|---|---|
| LR | 0,690 | 0,460 | 0,747 | 0,491 |
| RF | 0,688 | 0,465 | 0,751 | 0,475 |
| XGBoost | 0,686 | 0,447 | 0,754 | 0,476 |
| TabPFN | 0,693 | 0,454 | **0,776** | **0,500** |

### t2 (diabetes vs bukan)

| Model | Shanghai AUROC | NHANES AUROC |
|---|---|---|
| LR | 0,788 | 0,803 |
| RF | 0,753 | 0,784 |
| XGBoost | 0,738 | 0,802 |
| TabPFN | 0,790 | 0,809 |
| CDRS | 0,712 | 0,748 |

### Yang terlihat

1. **Di development**, TabPFN satu-satunya model yang signifikan lebih baik dari LR di t1, di kedua dataset. RF dan XGBoost tidak pernah mengalahkan LR. Artinya LR adalah baseline yang kuat untuk data ini.
2. **Di test NHANES**, keunggulan TabPFN bertahan (lebih tinggi 0,028 AUROC dari LR, signifikan).
3. **Di test Shanghai**, keunggulan TabPFN hilang. Keempat model setara.
4. **Di t2**, LR dan TabPFN setara di kedua dataset, dan keduanya mengalahkan CDRS.
5. **Prediabetes** tetap kelas tersulit: AUROC sekitar 0,61 di Shanghai dan 0,66 sampai 0,73 di NHANES. Sebagian besar kesalahan terjadi antar kelas yang bersebelahan (NGR tertukar dengan prediabetes, atau prediabetes dengan diabetes). Sangat jarang NGR tertukar langsung dengan diabetes.

### Kenapa TabPFN unggul di NHANES tapi tidak di Shanghai?

Ini **interpretasi**, belum terbukti secara langsung. Ada beberapa perbedaan yang mungkin menjelaskannya:

| Faktor | Shanghai | NHANES |
|---|---|---|
| Ukuran test set | Kecil (1.762 orang, 69 diabetes) | Besar (3.717 orang, 275 diabetes) |
| Rentang waktu test | Sekitar 4 minggu | 4 tahun |
| Perubahan proporsi kelas dev ke test | Cukup besar (kasus abnormal berkurang) | Stabil |
| Perbedaan profil antar kelas | Kecil, sinyal lemah | Lebih jelas, sinyal lebih kuat |
| Jumlah data latih | 4.111 | 7.714 |

Penurunan TabPFN di Shanghai bukan sekadar kebetulan statistik, karena CI selisihnya tidak mencakup keunggulan di development. Kalibrasinya (Brier score) juga setara dengan LR, jadi yang turun adalah kemampuan mengurutkan risiko. Kemungkinan penyebabnya adalah test block Shanghai yang pendek dan komposisi pasiennya berbeda dari development set. Di NHANES, test set lebih besar, lebih panjang, dan stabil, dan di sana TabPFN tetap unggul. Jadi hasil Shanghai lebih mungkin khas untuk test block itu, bukan kelemahan umum TabPFN.

### Kenapa model unggul atas CDRS?

CDRS memakai data yang hampir sama dengan f1 (umur, BMI, pinggang, tekanan darah, riwayat keluarga), tapi tidak dilatih ulang. Model dengan f2 punya tambahan data lab, dan dari situlah keunggulannya. Di NHANES semua model mengalahkan CDRS, tapi ini kemungkinan juga karena CDRS dibuat untuk populasi Tiongkok sehingga kurang cocok untuk populasi Amerika.
---

## 10. Tahap 5: Ukuran data latih (RQ3)

Model default, f2, tanpa balancing. Angka adalah macro AUROC t1.

| Model | Shanghai 100 | 250 | 500 | 1.000 | 2.000 | full | NHANES 100 | 250 | 500 | 1.000 | 2.000 | full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0,601 | 0,624 | 0,652 | 0,684 | 0,711 | 0,721 | 0,663 | 0,690 | 0,727 | 0,766 | 0,786 | 0,801 |
| RF | 0,659 | 0,682 | 0,690 | 0,705 | 0,715 | 0,720 | 0,713 | 0,748 | 0,765 | 0,774 | 0,783 | 0,788 |
| XGBoost | 0,627 | 0,658 | 0,676 | 0,688 | 0,703 | 0,715 | 0,691 | 0,730 | 0,748 | 0,761 | 0,770 | 0,774 |
| TabPFN | **0,673** | **0,702** | **0,716** | **0,731** | **0,743** | **0,749** | **0,739** | **0,774** | **0,786** | **0,795** | **0,802** | **0,808** |

"full" artinya seluruh training fold: sekitar 3.300 orang di Shanghai dan 6.200 di NHANES.

**Yang terlihat:**
- TabPFN unggul di **semua ukuran data** di kedua dataset.
- **Selisih TabPFN dengan LR paling besar saat data sedikit** (sekitar 0,08 di 250 orang), lalu menyempit saat data bertambah. Di full NHANES, selisihnya tinggal 0,007.
- Di kedua dataset, **TabPFN dengan 500 orang setara LR dengan 2.000 orang.**
- Selisih TabPFN dengan RF dan XGBoost relatif tetap.

**Kenapa?** TabPFN sudah "belajar" pola umum data tabel dari jutaan dataset sintetis saat pre-training. Pengetahuan ini membantu saat data sedikit. LR harus memperkirakan puluhan koefisien dari data yang ada, dan saat kasus diabetes hanya puluhan, perkiraannya belum stabil. Saat data banyak, koefisien LR menjadi stabil dan LR hampir menyusul.

Ini temuan **paling konsisten** di penelitian, karena polanya sama persis di dua populasi yang sangat berbeda.

Satu catatan: learning curve diukur di dalam development set. Belum diuji apakah keunggulan TabPFN saat data sedikit juga bertahan di test set.

---

## 11. Tahap 6: Interpretasi model (SHAP, Shanghai saja)

SHAP menunjukkan fitur mana yang paling memengaruhi prediksi. Analisis ini hanya dijalankan di Shanghai, dan untuk TabPFN dipakai permutation importance karena SHAP tidak dihitung untuk TabPFN.

**Untuk diabetes**, semua model memakai fitur utama yang sama:
- GGT (enzim hati)
- Umur
- Tekanan darah sistolik
- Rasio pinggang-panggul
- Neutrofil

Semuanya faktor risiko yang sudah dikenal. GGT berhubungan dengan perlemakan hati, dan neutrofil dengan peradangan ringan, yang keduanya berkaitan dengan resistensi insulin.

**Untuk prediabetes**, model tidak sepakat:
- LR menganggap minum teh, merokok, dan eGFR paling penting
- RF menganggap umur, GGT, dan trigliserida paling penting
- Urutan fitur LR juga berubah-ubah antar fold (korelasi Spearman 0,356), sedangkan RF stabil (0,917)

Artinya sinyal prediabetes tanpa data glukosa sangat lemah, dan sebagian yang dipelajari model hanya noise.

---

## 12. Chen (t3, IFG vs normal)

### Rancangan

Tahapnya sama dengan dataset lain (tahap 1 feature setting, tahap 2 balancing, tahap 3 tuning, evaluasi akhir di test set, learning curve), dengan dua perbedaan karena waktu komputasi:

1. **Satu validation fold, bukan 15.** Development (147.290 orang) dibagi dengan tabel fold 5-fold × 3 yang sama, tapi hanya fold pertama yang dipakai: sekitar 117.800 orang latih dan 29.500 orang validasi. Karena tidak ada variasi antar fold, perbandingan memakai uji DeLong di validation fold dengan koreksi Holm, bukan corrected resampled t-test. Aturan keputusan (threshold) tetap dipilih dari inner 3-fold di bagian latih, seperti di dataset lain.
2. **TabPFN sebagai ensemble partisi.** Data latih dibagi jadi bagian berisi paling banyak 10.000 orang (bertingkat menurut label). Satu TabPFN dilatih per bagian, semua TabPFN itu memprediksi orang validasi atau orang test yang sama, lalu probabilitasnya dirata-rata. Jadi setiap anggota hanya melihat paling banyak 10.000 orang: 12 anggota di validation fold, 15 anggota di model final. TabPFN memakai setelan default (tidak di-tune).

Selain itu: hanya f1 dan f2 (tidak ada f3), CDRS tidak dijalankan, dan SHAP tidak diulang. Waktu jalan seluruhnya 4,7 jam di Apple M5.

### Tahap 1: feature setting (validation fold, model default, i0)

| Model | AUROC f1 | AUROC f2 | f2 − f1 (p Holm) |
|---|---|---|---|
| LR | 0,802 | 0,812 | +0,010 (0,001) |
| RF | 0,766 | 0,802 | +0,036 (<0,001) |
| XGBoost | 0,780 | 0,787 | +0,007 (0,32) |
| TabPFN | **0,808** | **0,820** | +0,012 (<0,001) |

- Lab rutin (f2) menaikkan AUROC semua model, signifikan kecuali di XGBoost. Polanya sama dengan Shanghai dan NHANES.
- Dengan setelan default, TabPFN paling tinggi di f1 dan f2 (di atas LR 0,006 dan 0,009, keduanya signifikan).

### Tahap 2: balancing

i0 (tanpa resampling) terpilih untuk keempat model. i3 tidak menaikkan AUROC secara berarti dan membuat Brier score jauh lebih buruk untuk LR dan XGBoost (LR 0,028 menjadi 0,182).

### Tahap 3: tuning (validation fold, f2)

| Model | AUROC default | AUROC tuned | Selisih dengan LR (p Holm) |
|---|---|---|---|
| LR | 0,812 | 0,812 | – |
| RF | 0,802 | 0,817 | +0,005 (0,025) |
| XGBoost | 0,787 | **0,820** | +0,009 (<0,001) |
| TabPFN (default) | **0,820** | – | +0,009 (<0,001) |

- Tuning sangat membantu XGBoost (+0,033) dan RF (+0,015). LR tidak berubah.
- Setelah tuning, XGBoost menyamai TabPFN (0,8201 lawan 0,8202). AUPRC, Brier, dan log loss keduanya juga hampir sama.

### Evaluasi akhir di seluruh test set (64.543 orang, lokasi yang tidak pernah dipakai latih)

| Model | AUROC (95% CI) | AUPRC | Brier | Sensitivitas di spesifisitas 80% | F1 macro |
|---|---|---|---|---|---|
| LR (tuned) | 0,805 (0,798–0,813) | 0,146 | 0,0383 | 0,645 | 0,580 |
| RF (tuned) | 0,800 (0,792–0,808) | 0,143 | 0,0383 | 0,634 | 0,578 |
| XGBoost (tuned) | 0,802 (0,794–0,810) | 0,146 | 0,0382 | 0,636 | 0,575 |
| TabPFN (default) | **0,808 (0,800–0,815)** | **0,152** | **0,0381** | **0,652** | **0,585** |

DeLong terhadap LR (Holm): TabPFN +0,002 (p = 0,012), XGBoost −0,003 (p = 0,011), RF −0,005 (p = 0,002).

**Yang terlihat:**
- **Di test set, keempat model hampir sama.** TabPFN tertinggi di semua metrik, tapi selisihnya dengan LR hanya 0,002 AUROC. Meskipun signifikan karena datanya besar, selisih ini tidak berarti secara praktis. CI keempat model saling tumpang tindih.
- **XGBoost dan RF yang menyamai TabPFN di development turun sedikit lebih banyak di test** (−0,018 dan −0,017 AUROC, dibanding TabPFN −0,013 dan LR −0,006). Akibatnya LR menyusul ke atas mereka.
- **Recall rendah untuk semua model** (0,18 sampai 0,23 dengan aturan keputusan dari development). IFG hanya 3 sampai 4% dari data dan sinyalnya tanpa glukosa lemah, jadi sebagian besar kasus IFG tetap terlewat. TabPFN menangkap kasus paling banyak (23,2%), dengan spesifisitas sedikit lebih rendah.
- **Prevalensi berbeda antara development dan test** (IFG 3,0% lawan 4,2%). Karena itu Brier dan log loss di test lebih buruk untuk semua model, dan AUPRC justru lebih tinggi.

### Learning curve (validation fold, model default, rata-rata 3 seed)

| Orang latih (kasus IFG) | LR | RF | XGBoost | TabPFN | TabPFN − LR |
|---|---|---|---|---|---|
| 100 (3) | **0,721** | 0,668 | 0,672 | 0,710 | −0,011 |
| 250 (8) | 0,682 | 0,674 | 0,651 | **0,739** | +0,058 |
| 500 (15) | 0,737 | 0,715 | 0,691 | **0,769** | +0,033 |
| 1.000 (30) | 0,768 | 0,736 | 0,683 | **0,788** | +0,020 |
| 2.000 (61) | 0,781 | 0,752 | 0,709 | **0,801** | +0,020 |
| 10.000 (304) | 0,808 | 0,783 | 0,744 | **0,816** | +0,008 |
| 20.000 | 0,810 | 0,789 | 0,758 | **0,818** | +0,008 |
| 30.000 | 0,811 | 0,794 | 0,762 | **0,819** | +0,008 |
| 50.000 | 0,812 | 0,798 | 0,772 | **0,820** | +0,009 |
| 100.000 | 0,811 | 0,802 | 0,790 | **0,820** | +0,009 |
| 117.832 (seluruh fold, 3.581) | 0,812 | 0,802 | 0,787 | **0,820** | +0,009 |

Sampai 10.000 orang TabPFN adalah satu model biasa; di atasnya TabPFN berupa ensemble partisi (lihat catatan di bawah).

- **Pola RQ3 yang sama dengan Shanghai dan NHANES: keunggulan TabPFN paling besar saat data sedikit.** Selisih dengan LR sekitar 0,02 sampai 0,06 di 250 sampai 2.000 orang, lalu mengecil menjadi sekitar 0,008 mulai 10.000 orang. TabPFN dengan 500 orang setara LR dengan 1.000 orang, dan TabPFN dengan 1.000 orang sudah di atas LR dengan 2.000 orang.
- **Di 100 orang hasilnya belum bisa dibaca.** Sampel itu hanya berisi 3 kasus IFG, sehingga sebaran antar seed besar (sd 0,04 sampai 0,08) dan LR kebetulan di atas TabPFN di 2 dari 3 seed. Mulai 250 orang, TabPFN di atas LR di semua seed.
- **Di atas 10.000 orang semua kurva hampir datar** untuk LR dan TabPFN (naik sekitar 0,004). RF dan XGBoost masih naik, tapi tetap di bawah. Di tahap ini semua model memakai **setelan default**, sama seperti di dataset lain, jadi jarak yang besar ke XGBoost sebagian besar karena XGBoost belum di-tune (lihat tabel tuning).

### Catatan tentang ensemble partisi

Perbandingan di Chen sama dengan dataset lain: TabPFN dibandingkan dengan LR, RF, dan XGBoost pada orang validasi dan orang test yang sama, lalu dilihat polanya. Yang berbeda hanya cara TabPFN dijalankan. TabPFN hanya bisa memakai sekitar 10.000 orang sebagai data latih (konteks), sedangkan data latih Chen jauh lebih besar. Karena itu data latih dibagi menjadi beberapa bagian berisi paling banyak 10.000 orang. Satu TabPFN dilatih di tiap bagian, semua TabPFN itu memprediksi validation set atau test set yang sama, lalu probabilitasnya dirata-rata menjadi satu prediksi. LR, RF, dan XGBoost tetap dilatih di seluruh data latih.

Catatannya, TabPFN di Chen adalah gabungan beberapa model, bukan satu model yang melihat seluruh data, jadi kenaikan TabPFN di atas 10.000 orang sebagian berasal dari efek ensemble. Tapi efek itu kecil. Satu TabPFN dengan 10.000 orang saja sudah mencapai AUROC 0,816 di validation fold, dan ensemble 12 bagian hanya menambah 0,004 (0,820). Pada pemeriksaan terpisah di 20.000 orang (`src/chen_scale.py`), ensemble dua bagian juga setara dengan satu TabPFN yang melihat 20.000 orang sekaligus (0,8107 lawan 0,8101, p = 0,23). Jadi posisi TabPFN terhadap model lain di Chen tidak terutama ditentukan oleh ensemble.

### Keterbatasan

- Satu validation fold, jadi tidak ada sebaran antar fold. Perbandingan di development memakai DeLong pada orang yang sama.
- TabPFN tidak di-tune, sedangkan LR, RF, dan XGBoost di-tune.
- IFG hanya dari FPG, tanpa OGTT, jadi orang yang hanya punya toleransi glukosa terganggu masuk kelas normal.

---

## 13. Jawaban tiap RQ

| RQ | Jawaban |
|---|---|
| **RQ1**: pengaruh jenis data | Data lab rutin (f2) membantu sedikit tapi konsisten. Tes glikemik (f3) membantu paling banyak, tapi tidak lagi bebas glukosa. Pola ini sama di semua model dan kedua dataset. Di Chen, f2 juga menaikkan AUROC semua model (0,007 sampai 0,036). |
| **RQ2**: TabPFN vs model lain | TabPFN terbaik di development. Di test, unggul di NHANES tapi setara di Shanghai. LR adalah baseline kuat yang tidak pernah dikalahkan RF dan XGBoost. TabPFN tidak butuh tuning maupun balancing. Di Chen, TabPFN tanpa tuning disamai XGBoost yang di-tune di development, dan di test keempat model hampir sama (TabPFN 0,808, LR 0,805). |
| **RQ3**: pengaruh jumlah data | TabPFN paling berguna saat data sedikit. TabPFN dengan 500 orang setara LR dengan 2.000 orang, di Shanghai dan NHANES. Di Chen polanya sama: selisih TabPFN dengan LR 0,02 sampai 0,06 di 250 sampai 2.000 orang, lalu mengecil menjadi sekitar 0,008 mulai 10.000 orang (di atas 10.000, TabPFN berupa ensemble partisi). |
