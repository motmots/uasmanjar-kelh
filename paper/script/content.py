"""Isi paper. Satu-satunya sumber teks untuk DOCX dan PDF.

Konvensi di dalam teks:
  **tebal**, *miring*
  [@kunci] atau [@kunci1; @kunci2]  -> sitasi APA (lihat references.py)
  {fig:nama_fungsi} / {tab:id}       -> nomor gambar/tabel, diisi otomatis saat build

Jenis blok di ISI:
  ("h1", teks)            judul bab (gaya template: tebal 14 pt)
  ("h2", teks)            subbab bernomor otomatis: "1. Material"
  ("h3", teks)            sub-subbab bernomor otomatis: "2.1 ..."
  ("p", teks)             paragraf
  ("list", [teks, ...])   daftar bernomor
  ("eq", teks)            rumus satu baris di tengah
  ("fig", nama, caption, lebar_cm)
  ("tab", id, caption, header, baris, lebar_kolom_cm, catatan)
"""
from pathlib import Path

import pandas as pd

SKRIP = Path(__file__).resolve().parent
HASIL = SKRIP.parents[1] / "results"
DATA = SKRIP / "data"

KELAS = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS", "Backdoor", "Shellcode", "Analysis", "Worms"]


def angka(v, d=0):
    return f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


JUDUL = ("Klasifikasi Multikelas Serangan Jaringan pada NF-UNSW-NB15-v3: Perbandingan Metode Ensemble, "
         "Hybrid, dan Graph-Based dengan Tuning GridSearch dan TPE")

PENULIS = "Nama Anggota 1, Nama Anggota 2, Nama Anggota 3, Maryamah Maryamah"

ABSTRAK = [
    ("Background:", "Sistem deteksi intrusi berbasis machine learning sering dilaporkan nyaris sempurna, padahal akurasi tinggi pada data "
     "yang 94,6% isinya trafik normal bisa menutupi kegagalan total pada jenis serangan yang jarang. Duplikat antara data latih dan uji "
     "serta jalan pintas di dataset membuat masalah ini makin sulit terlihat. NF-UNSW-NB15-v3 adalah dataset NetFlow terbaru dengan fitur "
     "waktu, dan perbandingan multikelas yang ketat di atasnya belum tersedia."),
    ("Objective:", "Membandingkan 11 metode klasifikasi, termasuk dua metode hybrid dan satu metode berbasis graf, untuk membedakan 10 "
     "kelas trafik, sekaligus menguji apakah tuning hyperparameter dan cross-validation memberi manfaat yang nyata."),
    ("Methods:", "Data dieksplorasi, 960.324 baris duplikat dan enam kolom identitas dibuang, lalu data dibagi 70/15/15 secara "
     "berstrata. Tiga model terbaik di-tuning dengan GridSearch dan TPE (24 percobaan per metode), masing-masing dengan dan tanpa "
     "5-fold cross-validation. Model dinilai di data uji dengan macro-F1 dan paired bootstrap 10.000 kali, lalu kesalahan, fitur, "
     "dan waktu prediksinya dianalisis."),
    ("Results:", "Extra Trees hasil GridSearch mencapai macro-F1 uji 0,646 (akurasi 98,05%), tetapi lima model hasil tuning lainnya "
     "(0,634 sampai 0,640) tidak berbeda signifikan darinya. Tuning menaikkan macro-F1 0,02 sampai 0,04, sedangkan cross-validation "
     "tidak menaikkan skor uji meskipun waktunya sekitar 5 sampai 6 kali lebih lama. Autoencoder + XGBoost justru 0,030 lebih rendah dari "
     "XGBoost biasa, dan GCN hanya mencapai 0,495. Backdoor, Analysis, dan DoS adalah kelas tersulit, dan pola tetangga di ruang fitur "
     "berkorelasi 0,75 dengan kesalahan model."),
    ("Conclusion:", "Ensemble pohon yang di-tuning adalah pilihan terbaik untuk data ini, dan XGBoost hasil TPE (13,7 MB) setara "
     "dengan model terbaik dengan ukuran 16 kali lebih kecil. Batas utama skor ada pada data: jenis serangan yang tumpang tindih di "
     "ruang fitur NetFlow, label ambigu, dan artefak TTL dari testbed."),
]

KATA_KUNCI = "deteksi intrusi jaringan; NetFlow; klasifikasi multikelas; data timpang; graph neural network"


def tabel_komposisi():
    s = pd.read_csv(DATA / "split_per_kelas.csv", index_col=0).reindex(KELAS)
    baris = [[k, angka(r["asli"]), angka(r["tanpa_duplikat"]), angka(r["latih"]), angka(r["validasi"]), angka(r["uji"])] for k, r in s.iterrows()]
    t = s.sum()
    baris.append(["Total", angka(t["asli"]), angka(t["tanpa_duplikat"]), angka(t["latih"]), angka(t["validasi"]), angka(t["uji"])])
    return baris


def tabel_perbandingan():
    h = pd.read_csv(HASIL / "06_hasil_uji.csv")
    g = pd.read_csv(HASIL / "03b_hasil_gcn.csv")
    baris = []
    for i, r in h.iterrows():
        versi = "bawaan" if r["versi"].startswith("Tahap 3") else r["versi"]
        baris.append([str(i + 1), f"{r['model']} ({versi})", angka(r["macro_precision"], 3), angka(r["macro_recall"], 3),
                      angka(r["macro_F1"], 3), angka(100 * r["akurasi"], 2)])
    for j, r in g.sort_values("macro_F1_uji", ascending=False).iterrows():
        baris.append([str(len(baris) + 1), f"{r['model']} (graph-based)", "-", "-", angka(r["macro_F1_uji"], 3), angka(100 * r["akurasi_uji"], 2)])
    return baris


def tabel_cv():
    c = pd.read_csv(HASIL / "05c_ringkasan_cv_vs_tanpa_cv.csv")
    baris = []
    for _, r in c.iterrows():
        selisih = "sama" if r["sama"] else f"{angka(r['selisih_uji_CV_min_tanpa_CV'], 4)} [{angka(r['ci95_bawah'], 4)}; {angka(r['ci95_atas'], 4)}]"
        konf = lambda k: k.replace(".", ",").replace(" | ", "; ")
        baris.append([r["model"], konf(r["konfigurasi_tanpa_CV"]), konf(r["konfigurasi_CV"]),
                      angka(r["macro_F1_uji_tanpa_CV"], 4), angka(r["macro_F1_uji_CV"], 4), selisih,
                      angka(r["spearman_peringkat"], 2), f"{angka(r['menit_tanpa_CV'], 0)} / {angka(r['menit_CV'], 0)}"])
    return baris


ISI = [
    # ------------------------------------------------------------------ INTRODUCTION
    ("h1", "Introduction"),
    ("p", "Sistem deteksi intrusi jaringan (network intrusion detection system, NIDS) berbasis machine learning kini menjadi lapisan "
          "pertahanan yang umum, karena aturan statis tidak lagi cukup untuk mengikuti variasi serangan [@apruzzese2023role; @thakkar2021]. "
          "Banyak penelitian memakai data dalam format NetFlow, yaitu ringkasan per aliran yang ringan dikumpulkan di router dan switch "
          "sehingga realistis untuk dipasang di jaringan produksi [@sarhan2021; @sarhan2022; @fosic2023; @fraihat2023]."),
    ("p", "Angka kinerja yang dilaporkan sering lebih tinggi dari kemampuan model yang sebenarnya. Pada NF-UNSW-NB15-v3, 94,6% aliran adalah trafik "
          "normal (Benign). Model yang selalu menebak Benign sudah mendapat akurasi 94,6%, padahal macro-F1-nya hanya 0,097. Akurasi dan "
          "weighted-F1 di atas 0,97 yang lazim dilaporkan [@sarhan2021; @dai2026] dengan demikian bisa menyembunyikan F1 nol pada jenis serangan "
          "yang jarang. Di luar ketimpangan kelas, ada juga jebakan evaluasi yang lebih halus: baris duplikat yang jatuh di data latih dan "
          "data uji sekaligus, korelasi palsu yang muncul dari cara dataset direkam, dan generalisasi yang lemah ke jaringan lain "
          "[@arp2024; @kapoor2023; @flood2024; @lanvin2023; @apruzzese2023sok; @cantone2024]."),
    ("p", "NF-UNSW-NB15-v3 dirilis bersama delapan fitur jeda antarpaket (inter-packet arrival time, IAT) dan stempel waktu aliran "
          "[@luay2026; @luay2025]. Paper rilisnya menganalisis pola temporal, tetapi tidak menguji klasifikasi. Satu-satunya studi "
          "klasifikasi multikelas pada v3 yang kami temukan hanya melaporkan rata-rata berbobot [@dai2026]. Di sisi lain, literatur "
          "banyak menonjolkan model hybrid dan graph neural network (GNN) sebagai arah yang menjanjikan [@halbouni2022; @lo2022; @bilot2023], "
          "padahal perbandingan langsung dengan model klasik di bawah protokol yang sama dan bebas kebocoran masih jarang [@iqbal2026]."),
    ("p", "Penelitian ini mengisi celah tersebut dengan empat kontribusi:"),
    ("list", [
        "Protokol evaluasi bebas kebocoran yang didukung exploratory data analysis (EDA). EDA menunjukkan bahwa alamat IP, stempel "
        "waktu, dan TTL adalah jalan pintas di dataset ini, dan bahwa label ambigu membatasi akurasi maksimum di 99,90%.",
        "Perbandingan 11 metode (dasar, ensemble, neural network, dua hybrid, dan GCN) pada klasifikasi 10 kelas, dengan uji "
        "signifikansi paired bootstrap, bukan sekadar peringkat skor.",
        "Perbandingan GridSearch dengan Bayesian optimization (TPE), serta tuning dengan dan tanpa cross-validation, pada ruang "
        "pencarian dan anggaran percobaan yang sama.",
        "Analisis kesalahan yang mengaitkan tumpang tindih kelas di ruang fitur dengan kesalahan model, dilengkapi analisis fitur "
        "(SHAP, permutation importance, ablation IAT) dan biaya inferensi.",
    ]),
    ("p", "Bagian Related Works merangkum penelitian terkait. Bagian Methods menjelaskan data dan alur eksperimen, Result menyajikan EDA "
          "dan hasil eksperimen, Discussion membahas temuan dan keterbatasan, dan Conclusion menutup dengan arah penelitian berikutnya."),

    # ------------------------------------------------------------------ RELATED WORKS
    ("h1", "Related Works"),
    ("h2", "Dataset NetFlow dan UNSW-NB15"),
    ("p", "UNSW-NB15 direkam di testbed UNSW Canberra dengan generator trafik yang mencampur aktivitas "
          "normal dan sembilan kelompok serangan [@moustafa2015]. Sarhan dkk. mengonversinya ke format NetFlow dengan himpunan fitur "
          "standar supaya dataset IDS bisa dibandingkan dan digabung [@sarhan2021], lalu menguji generalisasi dan explainability feature set "
          "tersebut [@sarhan2022], membandingkan cara ekstraksi fitur [@sarhan2024], dan menguji deteksi serangan yang belum pernah dilihat "
          "model [@sarhan2023]. Versi ketiga menambahkan fitur waktu [@luay2026; @luay2025]. Pada UNSW-NB15 dan turunannya, klasifikasi "
          "multikelas pada data mentah yang timpang dikaji oleh Bacevicius dan Paulauskaite-Taraseviciene [-@bacevicius2023] serta More dkk. [-@more2024]. "
          "Pada NF-UNSW-NB15-v2, ALzaher dan AlJarullah melaporkan macro-F1 multikelas 0,71 dengan XGBoost setelah SMOTE dan PCA "
          "[@alzaher2025]."),
    ("h2", "Penanganan data timpang"),
    ("p", "Pendekatan yang umum adalah resampling [@abdelkhalek2023], pembobotan biaya per kelas [@gupta2022], ensemble "
          "dinamis [@ren2023], dan perbandingan sistematis berbagai teknik tersebut [@shanmugam2024]. Yang et al. menyoroti bahwa kelas "
          "serangan langka butuh perlakuan khusus karena skor rata-rata menutupinya [@yang2023]. Penelitian ini memilih cara paling "
          "sederhana yang tidak mengubah data uji: mengurangi Benign di data latih dan menjadikan pembobotan kelas sebagai hyperparameter."),
    ("h2", "Model hybrid dan deep learning"),
    ("p", "CNN-LSTM dipakai untuk menangkap pola lokal dan urutan pada fitur aliran "
          "[@halbouni2022; @thaljaoui2025], sedangkan autoencoder dipakai untuk meringkas fitur sebelum diklasifikasikan model lain "
          "[@hussein2026]. Seleksi fitur berbasis kepentingan statistik juga dipakai untuk menyederhanakan model deep learning "
          "[@thakkar2023]. Namun, pada data tabular umum, deep learning tidak selalu lebih baik dari gradient boosting dan model pohon "
          "[@shwartzziv2022; @grinsztajn2022]. Penelitian ini menguji ulang kedua klaim tersebut pada data dan protokol yang sama."),
    ("h2", "Klasifikasi berbasis graf"),
    ("p", "E-GraphSAGE memodelkan aliran sebagai sisi di graf host dan diuji pada dataset NetFlow "
          "[@lo2022]. Pendekatan ini dikembangkan ke arah self-supervised [@caville2022; @xu2024], explainable [@lo2023], konvolusi "
          "node-edge yang ringan [@altaf2023], embedding graf baru [@tran2024], attention multi-hop [@deng2025], dan pembelajaran "
          "kontrastif temporal [@wu2025; @dai2026]. Survei terbaru merangkum potensi dan tantangannya [@bilot2023; @zhong2024], dan "
          "Pujol-Perich dkk. menunjukkan GNN bisa tetap andal ketika penyerang mengubah karakteristik trafiknya [@pujolperich2022]. Iqbal mengingatkan bahwa graf "
          "yang dibangun dengan ikut memakai data uji membuat skor terlalu optimis, lalu mengusulkan evaluasi yang bebas kebocoran "
          "[@iqbal2026]. Protokol graf di penelitian ini mengikuti saran tersebut."),
    ("h2", "Evaluasi, tuning, dan explainability"),
    ("p", "Arp dkk. dan Apruzzese dkk. memetakan jebakan evaluasi ML di keamanan siber, mulai "
          "dari kebocoran data sampai korelasi palsu [@arp2024; @apruzzese2023sok]. Masalah serupa ditemukan sebagai cacat desain dan "
          "kesalahan label pada dataset benchmark [@flood2024; @lanvin2023], dan sebagai lemahnya generalisasi antar dataset "
          "[@cantone2024; @layeghy2023xai; @layeghy2023di]. Untuk tuning, Bischl dkk. merangkum grid search, random search, dan Bayesian "
          "optimization [@bischl2023]; TPE di Optuna [@akiba2019] dijelaskan rinci oleh Watanabe [-@watanabe2023], dan contoh penerapan "
          "tuning pada NIDS ada di Kilichev dan Kim [-@kilichev2023]. Bates dkk. menunjukkan bahwa cross-validation tidak mengestimasi "
          "galat model yang sedang dipakai, melainkan rata-rata galat model serupa [@bates2023]. Untuk explainability, SHAP berbasis pohon "
          "[@lundberg2020] sudah banyak dipakai pada IDS [@gaspar2024; @arreche2024; @barnard2022; @mohale2025]."),
    ("h2", "Posisi penelitian ini"),
    ("p", "Penelitian sebelumnya umumnya hanya menguji satu keluarga metode, melaporkan akurasi atau "
          "weighted-F1, atau memakai pembagian data acak tanpa menghapus duplikat. Penelitian ini menggabungkan semuanya dalam satu "
          "protokol: dataset v3 terbaru, duplikat dibuang sebelum pembagian, 11 metode termasuk hybrid dan graf, dua metode tuning "
          "dengan dan tanpa CV, serta uji signifikansi di data uji yang hanya dibuka sekali."),

    # ------------------------------------------------------------------ METHODS
    ("h1", "Methods"),
    ("p", "Bagian ini terdiri atas dua subbab. Subbab Material menjelaskan dataset dan komposisinya, sedangkan subbab Methodology "
          "menjelaskan alur eksperimen dari pembersihan data sampai analisis. Seluruh eksperimen ditulis sebagai notebook Python "
          "yang bisa dijalankan ulang, dengan seed 42."),
    ("h2", "Material"),
    ("p", "Data yang dipakai adalah NF-UNSW-NB15-v3 dari repositori dataset NIDS University of Queensland [@luay2026]. Dataset ini berisi "
          "2.365.424 aliran NetFlow dengan 55 kolom: 53 fitur, label biner (`Label`), dan jenis trafik (`Attack`). Kolom `Attack` menjadi "
          "target dengan 10 kelas, yaitu Benign dan sembilan serangan: Exploits, Fuzzers, Generic, Reconnaissance, DoS, Backdoor, Shellcode, "
          "Analysis, dan Worms. Trafiknya berasal dari dua sesi rekaman UNSW-NB15 pada 22 Januari dan 18 Februari 2015 [@moustafa2015], "
          "sedangkan versi ketiga menambahkan dua stempel waktu dan delapan fitur IAT [@luay2025]. Kualitas kolomnya baik: tidak ada nilai "
          "negatif, dan satu-satunya masalah adalah 181.561 nilai tak hingga di dua kolom laju byte."),
    ("p", "Tabel {tab:komposisi} memperlihatkan komposisi kelas sebelum dan sesudah duplikat dihapus, serta pembagian akhirnya. Rasio "
          "kelas terbesar dan terkecil mencapai 14.163 : 1, dan data uji hanya berisi 22 aliran Worms dan 184 aliran Analysis."),
    ("tab", "komposisi", "Komposisi kelas NF-UNSW-NB15-v3 dan hasil pembagian data",
     ["Kelas", "Data asli", "Tanpa duplikat", "Latih", "Validasi", "Uji"], tabel_komposisi(), [3.4, 2.5, 2.7, 2.3, 2.3, 2.3],
     "Benign di data latih dikurangi menjadi 200.000 aliran. Validasi dan uji tetap memakai proporsi asli."),
    ("h2", "Methodology"),
    ("p", "Alur penelitian terdiri atas delapan langkah (Gambar {fig:fig01_alur_penelitian}). Prinsip yang dijaga sepanjang alur: "
          "semua keputusan, termasuk pemilihan model dan hyperparameter, diambil dari data latih dan validasi. Data uji baru dibuka di "
          "langkah ketujuh dan hanya sekali."),
    ("fig", "fig01_alur_penelitian", "Alur penelitian. Kotak merah menandai satu-satunya langkah yang memakai data uji.", 15.0),
    ("h3", "Pembersihan dan pembagian data"),
    ("p", "Enam kolom dibuang karena bisa dihafal model tanpa mempelajari perilaku trafik: alamat IP sumber dan tujuan, port sumber, "
          "stempel waktu mulai dan selesai, serta `DNS_QUERY_ID` yang merupakan nomor transaksi acak. EDA di bagian Result menunjukkan "
          "bahwa IP dan waktu benar-benar menjadi jalan pintas di dataset ini. Setelah itu tersisa 47 fitur."),
    ("p", "Baris duplikat, yaitu baris yang fitur dan labelnya sama persis, dihapus sebelum data dibagi. Langkah ini mencegah baris "
          "kembar jatuh di data latih dan uji sekaligus, yang merupakan bentuk kebocoran data yang paling umum [@kapoor2023]. Data yang "
          "tersisa (1.405.100 aliran) dibagi 70% latih, 15% validasi, dan 15% uji secara berstrata. Benign di data latih kemudian "
          "dikurangi secara acak menjadi 200.000 aliran supaya pelatihan lebih ringan dan tidak terlalu didominasi satu kelas."),
    ("h3", "Preprocessing"),
    ("p", "`PROTOCOL` dan `L7_PROTO` adalah kode, jadi diubah dengan one-hot encoding; kategori yang muncul kurang dari 100 kali "
          "digabung. Kolom kode lain seperti port dan TCP flags tetap numerik supaya jumlah kolom tidak meledak. Nilai tak hingga diubah "
          "menjadi kosong lalu diisi median data latih. Karena semua fitur numerik bernilai nol atau positif dan sangat menceng, fitur "
          "ditransformasi dengan log(1 + x) lalu distandarkan. Semua parameter preprocessing dipelajari dari data latih saja. Hasilnya "
          "77 kolom input."),
    ("h3", "Sebelas metode klasifikasi"),
    ("p", "Tabel {tab:metode} merangkum metode yang dibandingkan. Sepuluh metode pertama dilatih dengan pengaturan bawaan library "
          "supaya perbandingannya adil sebelum tuning. Tiga neural network dilatih dengan Adam (learning rate 0,001), batch 512, "
          "maksimal 30 epoch, dan early stopping pada 10% potongan data latih, bukan pada data validasi."),
    ("tab", "metode", "Metode yang dibandingkan dan konfigurasi awalnya",
     ["No", "Metode", "Kelompok", "Konfigurasi"],
     [["1", "Logistic Regression", "Dasar", "max_iter = 1000"],
      ["2", "kNN", "Dasar", "k = 5 (bawaan)"],
      ["3", "Decision Tree", "Dasar", "bawaan scikit-learn"],
      ["4", "Random Forest", "Ensemble", "100 pohon (bawaan)"],
      ["5", "Extra Trees", "Ensemble", "100 pohon (bawaan)"],
      ["6", "XGBoost", "Ensemble", "100 ronde, learning rate 0,3, kedalaman 6 [@chen2016]"],
      ["7", "LightGBM", "Ensemble", "bawaan"],
      ["8", "MLP", "Neural network", "dua lapis tersembunyi 128 dan 64, ReLU, dropout 0,1"],
      ["9", "CNN-LSTM", "Hybrid", "Conv1D 32 filter (kernel 3) dan max pooling, lalu LSTM 64 unit"],
      ["10", "Autoencoder + XGBoost", "Hybrid", "encoder 77-64-16 meringkas fitur, lalu XGBoost bawaan"],
      ["11", "GCN pada graf kNN", "Graph-based", "k = 10, dua lapis 64 dengan residual, 200 epoch; versi berbobot dan tanpa bobot"]],
     [0.9, 3.6, 2.6, 9.0], None),
    ("p", "Untuk metode hybrid, CNN-LSTM membaca 77 kolom sebagai deret satu kanal: konvolusi menangkap pola antarkolom yang berdekatan, "
          "lalu LSTM membaca urutannya. Autoencoder + XGBoost menggabungkan pembelajaran representasi tanpa label dengan klasifier "
          "boosting; ukuran ringkasan dipilih dari 8, 16, dan 32 berdasarkan macro-F1 validasi, dan yang terbaik adalah 16."),
    ("p", "Pada metode berbasis graf, setiap aliran menjadi satu simpul. Simpul latih dihubungkan ke 10 simpul latih terdekat menurut "
          "jarak Euclidean pada fitur hasil preprocessing. Simpul validasi dan uji hanya dihubungkan ke simpul latih, tanpa sisi antar "
          "simpul uji, sehingga model tidak pernah melihat data uji saat dilatih [@iqbal2026]. GCN dua lapis memakai agregasi rata-rata "
          "tetangga, batch normalization, ReLU, dropout 0,2, dan sambungan residual, lalu dilatih dengan Adam (learning rate 0,01) secara "
          "full-batch selama 200 epoch. Dua versi diuji: cross-entropy biasa dan cross-entropy berbobot dengan bobot kelas "
          "min(N / (C n_c), 100)."),
    ("h3", "Tuning hyperparameter"),
    ("p", "Tiga model dengan macro-F1 validasi tertinggi, yaitu Random Forest, Extra Trees, dan XGBoost, di-tuning dengan dua metode "
          "dengan anggaran yang sama, yaitu 24 percobaan per model. GridSearch mencoba seluruh kombinasi grid pada Tabel {tab:ruang}. "
          "Bayesian optimization memakai Tree-structured Parzen Estimator (TPE) di Optuna [@akiba2019; @watanabe2023]: 10 percobaan "
          "pertama dipilih acak, lalu sisanya dipilih dari model pengganti TPE, di dalam rentang yang sama dengan grid. Setiap percobaan "
          "dinilai dengan macro-F1 validasi. Kepentingan tiap hyperparameter dihitung dengan fANOVA dari Optuna."),
    ("tab", "ruang", "Ruang pencarian hyperparameter",
     ["Model", "Hyperparameter", "GridSearch", "TPE"],
     [["RF dan ET", "n_estimators", "100, 300", "100 sampai 300 (kelipatan 25)"],
      ["", "max_features", "sqrt, 0,5, 1,0", "0,11 sampai 1,0"],
      ["", "min_samples_leaf", "1, 2", "1, 2"],
      ["", "class_weight", "tanpa, balanced", "tanpa, balanced"],
      ["XGBoost", "n_estimators", "100, 300", "100 sampai 300 (kelipatan 25)"],
      ["", "learning_rate", "0,1, 0,3", "0,1 sampai 0,3 (skala log)"],
      ["", "max_depth", "6, 10, 15", "6 sampai 15"],
      ["", "class_weight", "tanpa, balanced", "tanpa, balanced"]],
     [2.4, 3.4, 3.9, 6.4], "Nilai sqrt setara dengan porsi 0,11 (8 dari 77 kolom)."),
    ("h3", "Tuning dengan dan tanpa cross-validation"),
    ("p", "GridSearch di atas adalah versi tanpa CV: setiap kombinasi dinilai pada satu set validasi. Sebagai pembanding, 24 kombinasi "
          "yang sama dinilai ulang dengan rata-rata macro-F1 5-fold stratified cross-validation di data latih, sesuai saran 5 atau 10 "
          "fold untuk data berukuran sedang [@bischl2023]. Kalau versi CV memilih konfigurasi yang berbeda, konfigurasi itu dilatih "
          "ulang di seluruh data latih lalu dinilai di data uji. Yang dibandingkan adalah skor uji, kestabilan peringkat (korelasi "
          "Spearman antara peringkat kedua versi), ketepatan perkiraan, dan waktu komputasi."),
    ("h3", "Evaluasi"),
    ("p", "Di data uji dinilai 16 model (10 model bawaan dan 6 model hasil tuning) serta dua versi GCN. Metrik utamanya macro-F1, yaitu "
          "rata-rata F1 dari 10 kelas sehingga setiap kelas berbobot sama:"),
    ("eq", "macro-F1 = (1/K) Σₖ 2·Pₖ·Rₖ / (Pₖ + Rₖ),   K = 10"),
    ("p", "dengan Pₖ dan Rₖ adalah precision dan recall kelas k. Akurasi, weighted-F1, dan false alarm rate (FAR, porsi Benign yang "
          "dianggap serangan) dilaporkan sebagai pelengkap. Karena kelas kecil seperti Worms hanya berisi 22 aliran di data uji, selisih "
          "skor antarmodel diuji dengan paired bootstrap 10.000 kali [@bergkirkpatrick2012]: baris uji diambil ulang dengan pengembalian, "
          "dan macro-F1 semua model dihitung dari sampel yang sama. Hasilnya berupa interval kepercayaan 95% dan p-value yang dikoreksi "
          "dengan metode Holm."),
    ("h3", "Analisis lanjutan"),
    ("p", "Analisis kesalahan memakai confusion matrix, irisan kesalahan antar model, dan penandaan baris berlabel ambigu. Fitur "
          "dianalisis dengan SHAP TreeExplainer [@lundberg2020] dan permutation importance di data uji. Untuk permutation importance, "
          "fitur dengan korelasi Spearman |ρ| ≥ 0,9 dikelompokkan dan diacak bersama, karena fitur yang saling berkorelasi bisa terlihat "
          "kurang penting kalau diacak sendiri-sendiri. Delapan fitur IAT diuji dengan ablation: Random Forest terbaik dilatih ulang tanpa "
          "fitur tersebut. Terakhir, waktu prediksi diukur untuk 100 aliran (10 per kelas) mulai dari data mentah, dengan 1 thread, "
          "sebanyak 100 ulangan, di laptop Intel Core i5-12450HX dengan RAM 12,6 GB tanpa GPU."),

    # ------------------------------------------------------------------ RESULT
    ("h1", "Result"),
    ("p", "Hasil disajikan berurutan sesuai alur penelitian: EDA, perbandingan 11 metode di data validasi, tuning, perbandingan CV, "
          "evaluasi di data uji, lalu analisis per kelas, fitur, dan waktu prediksi."),
    ("h2", "Exploratory data analysis"),
    ("p", "Gambar {fig:fig02_data_kelas}(a) memperlihatkan ketimpangan kelas. Benign berjumlah 2.237.731 aliran, sedangkan Worms hanya "
          "158. Sebanyak 960.324 baris (40,6%) adalah duplikat, dan hampir semuanya (930.380) berasal dari Benign. Temuan yang lebih "
          "penting ada di Gambar {fig:fig02_data_kelas}(b): sebagian baris berlabel ambigu, artinya vektor fiturnya identik tetapi labelnya "
          "berbeda. Ambiguitas ini hanya terjadi antar jenis serangan dan tidak pernah melibatkan Benign. Generic paling parah, dengan "
          "71,4% barisnya ambigu, disusul Reconnaissance (31,6%) dan Backdoor (24,9%). Pasangan yang paling sering berbagi vektor fitur "
          "adalah Fuzzers dan Exploits. Setelah duplikat dihapus, 2.374 baris tetap ambigu, sehingga bahkan model sempurna pun tidak bisa "
          "melampaui akurasi 99,90%."),
    ("fig", "fig02_data_kelas", "Distribusi kelas (a) dan status baris per kelas (b). Angka di kanan panel (b) adalah porsi baris ambigu.", 16.0),
    ("p", "EDA juga menemukan tiga jalan pintas. Pertama, seluruh aliran serangan dikirim dari empat host 175.45.176.0 sampai "
          "175.45.176.3 ke subnet 149.171.126.0/24, dan tidak satu pun aliran Benign berasal dari host tersebut "
          "(Gambar {fig:fig03_jalan_pintas}b). Kedua, tiap jenis serangan muncul pada jam tertentu: di sesi pertama serangan hanya terjadi "
          "pada dua jam awal, dan Backdoor hampir seluruhnya terjadi dalam sekitar 30 menit di awal sesi kedua. Ketiga, TTL hampir "
          "memisahkan Benign dari serangan dengan sendirinya: 99,7% aliran Benign punya MIN_TTL = 31, sedangkan 99,9% aliran serangan "
          "punya MIN_TTL = 62 atau 254 (Gambar {fig:fig03_jalan_pintas}a). IP dan waktu sudah dibuang di tahap pembersihan. TTL tetap "
          "dipakai karena merupakan atribut paket yang sah, tetapi dampaknya dibahas di bagian Discussion."),
    ("fig", "fig03_jalan_pintas", "Jalan pintas di dataset: nilai MIN_TTL (a) dan subnet asal (b) per kelas, dihitung sebagai persen aliran dalam kelas.", 16.0),
    ("p", "Temuan EDA lainnya mendasari pilihan preprocessing. Transformasi log(1 + x) menurunkan median |skewness| fitur numerik dari "
          "9,3 menjadi 0,59. Dua fitur IAT minimum hampir selalu bernilai nol, dan enam fitur IAT lainnya berkorelasi 0,89 sampai 0,93 "
          "dengan fitur durasi dan laju yang sudah ada. Secara keseluruhan, 18 pasangan fitur punya korelasi Spearman |ρ| ≥ 0,95."),
    ("h2", "Perbandingan 11 metode di data validasi"),
    ("p", "Gambar {fig:fig04_validasi_11_metode} menunjukkan bahwa ketiga model ensemble pohon menempati posisi teratas: Random Forest "
          "(0,618), Extra Trees (0,607), dan XGBoost (0,602). Kedua metode hybrid berada di tengah, yaitu Autoencoder + XGBoost (0,577) "
          "dan CNN-LSTM (0,538). GCN berbobot hanya mencapai 0,486, dan tanpa bobot kelas turun ke 0,418, lebih rendah dari Logistic "
          "Regression (0,443). Akurasi sepuluh metode non-graf berada di rentang sempit 97,5% sampai 98,1%, sedangkan macro-F1 kesebelas metode tersebar "
          "dari 0,42 sampai 0,62. Akurasi dengan demikian tidak bisa dipakai untuk memilih model pada data ini."),
    ("fig", "fig04_validasi_11_metode", "Macro-F1 validasi 11 metode dengan pengaturan awal. Merah: hybrid, biru: graph-based.", 15.0),
    ("h2", "Tuning hyperparameter"),
    ("p", "Tuning menaikkan macro-F1 validasi semua model (Gambar {fig:fig05_tuning}a): Random Forest dari 0,617 menjadi 0,638 "
          "(GridSearch), Extra Trees dari 0,607 menjadi 0,634 (TPE), dan XGBoost dari 0,602 menjadi 0,638 (TPE). GridSearch dan TPE "
          "menghasilkan skor yang hampir sama; selisih terbaiknya kurang dari 0,007. Total waktu tuning tiga model adalah 75,7 menit "
          "untuk GridSearch dan 126,1 menit untuk TPE, karena banyak percobaan TPE memakai hutan besar dengan max_features tinggi. Gambar {fig:fig05_tuning}b "
          "menunjukkan bahwa min_samples_leaf adalah hyperparameter terpenting di Random Forest dan Extra Trees (kepentingan fANOVA 0,93 "
          "dan 0,86), sedangkan di XGBoost yang terpenting adalah max_depth (0,50). Jumlah pohon hampir tidak berpengaruh. Pengaruh "
          "class_weight juga diuji dengan 5-fold dan hasilnya tidak signifikan di ketiga model (p = 0,39, 0,79, dan 0,19)."),
    ("fig", "fig05_tuning", "Macro-F1 validasi sebelum dan sesudah tuning (a) dan kepentingan hyperparameter menurut fANOVA dari percobaan TPE (b).", 16.0),
    ("h2", "Tuning dengan dan tanpa cross-validation"),
    ("p", "Tabel {tab:cv} dan Gambar {fig:fig06_cv_vs_tanpa_cv} membandingkan kedua cara menilai. Untuk Extra Trees, kedua versi "
          "memilih konfigurasi yang sama. Untuk Random Forest dan XGBoost, konfigurasinya berbeda, tetapi selisih skor ujinya kecil "
          "(+0,0035 dan -0,0012) dan interval 95%-nya mencakup nol, sehingga tidak signifikan (p Holm = 0,39). Peringkat 24 kombinasi "
          "menurut kedua versi juga konsisten (Spearman 0,73 sampai 0,90). Perbedaan terbesar ada pada biaya: GridSearch dengan CV butuh 138 "
          "sampai 198 menit per model, sekitar 5 sampai 6 kali lebih lama dari versi tanpa CV. Skor CV juga lebih jauh dari skor uji "
          "(selisih 0,010 sampai 0,021) dibanding skor validasi (0,001 sampai 0,016). Penyebab yang paling mungkin adalah perbedaan "
          "sebaran kelas: Benign di data latih sekitar 75%, sedangkan di data uji sekitar 93%."),
    ("tab", "cv", "Perbandingan GridSearch tanpa CV dan dengan 5-fold CV",
     ["Model", "Pilihan tanpa CV", "Pilihan CV", "F1 uji tanpa CV", "F1 uji CV", "Selisih [IK 95%]", "Spearman", "Menit"],
     tabel_cv(), [2.0, 2.6, 2.6, 1.6, 1.5, 3.0, 1.4, 1.5],
     "Konfigurasi ditulis sebagai n_estimators; max_features atau learning_rate; min_samples_leaf atau max_depth; class_weight. "
     "Kolom menit: tanpa CV / dengan CV."),
    ("fig", "fig06_cv_vs_tanpa_cv", "Skor uji konfigurasi terpilih (a) dan waktu GridSearch (b) untuk versi tanpa CV dan dengan 5-fold CV. Pada Extra Trees kedua titik berimpit karena konfigurasinya sama.", 16.0),
    ("h2", "Evaluasi di data uji"),
    ("p", "Tabel {tab:perbandingan} adalah tabel perbandingan metode di data uji. Extra Trees hasil GridSearch mencapai macro-F1 "
          "tertinggi, yaitu 0,646, dengan akurasi 98,05% dan FAR hanya 0,012%. Namun, Gambar {fig:fig07_hasil_uji} menunjukkan bahwa "
          "keunggulannya tidak meyakinkan: lima model hasil tuning lainnya (0,634 sampai 0,640) tidak berbeda signifikan darinya "
          "(p Holm ≥ 0,23). Sebaliknya, semua model dengan pengaturan bawaan, termasuk versi bawaan dari tiga model yang sama, lebih rendah "
          "secara signifikan (p Holm ≤ 0,011). Tuning memberi peningkatan yang nyata, tetapi setelah tuning Random Forest, Extra Trees, "
          "dan XGBoost tidak bisa dibedakan dengan data uji ini. Selisih skor uji dan validasi semua model "
          "kecil (-0,004 sampai +0,017), sehingga tidak ada tanda overfitting terhadap data validasi."),
    ("tab", "perbandingan", "Comparison method di data uji (macro precision, macro recall, dan macro-F1)",
     ["No", "Method", "P", "R", "F1-Score", "Akurasi (%)"], tabel_perbandingan(), [0.9, 7.6, 1.6, 1.6, 1.8, 2.1],
     "Precision dan recall GCN tidak dicatat saat eksperimen, sehingga hanya macro-F1 dan akurasinya yang dilaporkan."),
    ("fig", "fig07_hasil_uji", "Macro-F1 data uji 16 model dengan interval 95% paired bootstrap. Area merah: model yang tidak berbeda signifikan dengan model terbaik.", 15.5),
    ("h2", "Kinerja per kelas"),
    ("p", "Gambar {fig:fig08_f1_per_kelas} merinci F1 per kelas. Benign terdeteksi hampir sempurna oleh semua model (F1 1,00), "
          "sedangkan F1 jenis serangan jauh lebih bervariasi. Pada model terbaik, F1 tertinggi dicapai Worms (0,87), Exploits (0,79), dan Fuzzers "
          "(0,76), sedangkan F1 terendah adalah DoS (0,46), Analysis (0,36), dan Backdoor (0,19). Confusion matrix pada "
          "Gambar {fig:fig09_confusion_matrix} memperlihatkan ke mana kesalahan itu pergi: 35% Backdoor ditebak Fuzzers dan 35% lagi "
          "ditebak Exploits, 39% DoS ditebak Exploits, dan 56% Analysis ditebak Exploits. Semua kesalahan terjadi antar serangan; hampir "
          "tidak ada serangan yang lolos sebagai Benign."),
    ("fig", "fig08_f1_per_kelas", "F1 per kelas di data uji untuk model terpilih.", 15.0),
    ("fig", "fig09_confusion_matrix", "Confusion matrix Extra Trees (GridSearch) di data uji, dinormalkan per kelas sebenarnya.", 12.5),
    ("h2", "Analisis fitur dan waktu prediksi"),
    ("p", "Permutation importance (Gambar {fig:fig11_fitur}a) menempatkan kelompok TTL dan MIN_IP_PKT_LEN di urutan pertama untuk ketiga "
          "model: mengacaknya menurunkan macro-F1 sekitar 0,48. L7_PROTO menyusul dengan penurunan sekitar 0,25. Untuk pasangan kesalahan "
          "terbesar, yaitu Exploits yang ditebak Fuzzers, SHAP menunjukkan bahwa L7_PROTO, port tujuan, dan TCP flags klien paling "
          "mendorong prediksi ke arah Fuzzers (Gambar {fig:fig11_fitur}b). Ablation menunjukkan bahwa delapan fitur IAT baru di v3 tidak "
          "menambah skor: membuangnya hanya menurunkan macro-F1 uji 0,004 (IK 95% -0,010 sampai 0,002; p = 0,087)."),
    ("fig", "fig11_fitur", "Permutation importance per kelompok fitur di data uji (a) dan fitur yang paling mendorong Exploits ditebak Fuzzers menurut SHAP (b).", 16.0),
    ("p", "Dari sisi biaya (Gambar {fig:fig13_waktu_vs_skor}), XGBoost hasil TPE memprediksi 100 aliran dalam 37,5 ms dengan file 13,7 MB. "
          "Extra Trees terbaik butuh 108,4 ms dan 215,7 MB, sementara kNN butuh 804 ms karena harus mencari tetangga di seluruh data "
          "latih. GCN berbobot butuh 283 ms, karena setiap prediksi juga harus mencari 10 tetangga terdekat."),
    ("fig", "fig13_waktu_vs_skor", "Waktu prediksi 100 aliran (1 thread, waktu tercepat dari 100 ulangan) terhadap macro-F1 uji. Luas titik sebanding dengan ukuran file model.", 15.5),

    # ------------------------------------------------------------------ DISCUSSION
    ("h1", "Discussion"),
    ("h2", "Keunggulan ensemble pohon"),
    ("p", "Data NetFlow berupa tabel heterogen: hitungan byte yang sangat menceng, kode port, TCP flags, "
          "dan TTL yang bersifat diskret. Fungsi pemisah antarkelas di data seperti ini tidak mulus, dan ensemble pohon menangani ambang "
          "tajam seperti itu dengan baik. Temuan ini konsisten dengan studi data tabular [@shwartzziv2022; @grinsztajn2022] dan dengan "
          "evaluasi bebas kebocoran pada NF-UNSW-NB15-v2, yang juga menempatkan XGBoost di atas GNN [@iqbal2026]."),
    ("h2", "Kinerja model hybrid"),
    ("p", "Autoencoder + XGBoost lebih rendah 0,030 dari XGBoost bawaan (IK 95% -0,053 sampai "
          "-0,009; p Holm = 0,009). Karena klasifiernya sama, selisih ini sepenuhnya akibat peringkasan 77 kolom menjadi 16 angka. "
          "Gambar {fig:fig12_hybrid} menunjukkan bahwa kerugian terbesar terjadi pada kelas kecil, misalnya Worms (-0,15), DoS, dan "
          "Backdoor, karena autoencoder belajar merekonstruksi pola mayoritas. CNN-LSTM sedikit lebih baik dari MLP (+0,012), tetapi tidak "
          "signifikan (p Holm = 0,050): keuntungannya hanya di Analysis (+0,37), dibayar dengan penurunan di DoS (-0,15) dan Generic "
          "(-0,07). Urutan kolom pada data tabel bersifat buatan, sehingga konvolusi dan LSTM tidak menemukan struktur yang tidak bisa "
          "ditangkap MLP. Laporan keunggulan CNN-LSTM [@halbouni2022; @thaljaoui2025] dan autoencoder hybrid [@hussein2026] umumnya "
          "dibandingkan dengan metode yang tidak di-tuning, dan belum tentu bertahan dalam protokol yang sama."),
    ("fig", "fig12_hybrid", "Selisih F1 per kelas antara model hybrid dan model non-hybrid yang paling mirip.", 15.5),
    ("h2", "Kinerja GCN pada graf kemiripan fitur"),
    ("p", "GCN berbobot kalah dari kNN biasa (-0,096), dari MLP (-0,046), dan dari model "
          "terbaik (-0,151), semuanya signifikan (p < 0,001). Graf kNN hanya berisi kemiripan fitur, informasi yang sudah dipakai langsung "
          "oleh kNN dan model pohon. Metode GNN yang berhasil di literatur membangun graf komunikasi antar host berdasarkan alamat IP "
          "[@lo2022; @caville2022; @wu2025]. Di dataset ini, IP justru jalan pintas yang sempurna karena seluruh serangan datang dari "
          "empat host. Temuan ini memunculkan pertanyaan yang belum terjawab: seberapa besar keunggulan GNN berbasis host yang dilaporkan berasal dari "
          "perilaku trafik, dan seberapa besar dari identitas penyerang di testbed. Studi GNN kontrastif temporal pada v3 sendiri hanya "
          "mencapai macro-F1 sekitar 0,35 jika dihitung dari F1 per kelasnya [@dai2026]."),
    ("h2", "Manfaat tuning dan cross-validation"),
    ("p", "Kenaikan 0,02 sampai 0,04 dari tuning signifikan, sedangkan pilihan antara GridSearch dan TPE "
          "hampir tidak berpengaruh dalam ruang pencarian empat dimensi dengan 24 percobaan. Hal ini sejalan dengan tinjauan Bischl dkk.: "
          "grid search masih memadai untuk ruang berdimensi rendah, sedangkan keunggulan Bayesian optimization lebih terasa pada ruang "
          "yang besar atau percobaan yang mahal [@bischl2023]. Cross-validation juga tidak memberi "
          "keuntungan. Dengan 210.765 baris validasi, satu set validasi sudah cukup stabil untuk memilih konfigurasi. CV justru "
          "mengestimasi kinerja pada sebaran kelas data latih yang berbeda dari data uji, dan secara umum CV mengestimasi rata-rata "
          "galat model serupa, bukan galat model yang akhirnya dipakai [@bates2023]."),
    ("h2", "Sumber kesalahan klasifikasi"),
    ("p", "Pola kesalahan model sudah tampak di EDA, sebelum model apa pun dilatih. Gambar "
          "{fig:fig10_tetangga_vs_kesalahan}a menghitung, untuk setiap aliran di sampel seimbang, kelas dari 10 tetangga terdekatnya. "
          "Benign 99,5% dikelilingi Benign, tetapi Backdoor, DoS, dan Exploits hanya 33 sampai 38% dikelilingi kelasnya sendiri. Porsi "
          "tetangga dari kelas lain ini berkorelasi 0,75 (Spearman) dengan porsi kesalahan model di data uji "
          "(Gambar {fig:fig10_tetangga_vs_kesalahan}b). Sebanyak 3.244 aliran uji salah ditebak oleh ketiga model terbaik sekaligus, "
          "termasuk 75,8% aliran Backdoor dan 50,7% aliran DoS. Hanya sekitar 6% kesalahan yang jatuh di baris berlabel ambigu. Dengan "
          "demikian, penyebab utamanya adalah tumpang tindih fitur: Exploits, Fuzzers, DoS, dan Backdoor memakai protokol aplikasi, port, dan pola "
          "TCP yang mirip, seperti terlihat dari hasil SHAP. Pencilan di Gambar {fig:fig10_tetangga_vs_kesalahan}b adalah Analysis ke "
          "Exploits: tetangganya jarang dari Exploits, tetapi 56% Analysis tetap ditebak Exploits oleh Extra Trees tanpa bobot kelas. "
          "Semua aliran Analysis memakai HTTP di port 80, sama seperti sekitar sepertiga aliran Exploits, sehingga model tanpa bobot kelas "
          "cenderung memilih kelas yang jauh lebih besar. Random Forest dengan bobot balanced mencapai F1 Analysis 0,42, lebih tinggi dari 0,36."),
    ("fig", "fig10_tetangga_vs_kesalahan", "Kelas dari 10 tetangga terdekat di ruang fitur, dihitung saat EDA tanpa model (a), dan hubungannya dengan kesalahan Extra Trees di data uji untuk 90 pasangan kelas (b).", 16.0),
    ("h2", "Jalan pintas dan keterbatasan"),
    ("p", "FAR 0,012% terlihat sangat baik, tetapi sebagian besar berasal dari TTL yang hampir "
          "memisahkan Benign dan serangan. TTL ditentukan oleh sistem operasi dan jarak hop di testbed, bukan oleh perilaku serangan, "
          "sehingga ini adalah contoh korelasi palsu yang diperingatkan Arp dkk. [-@arp2024] dan cacat desain dataset benchmark "
          "[@flood2024]. Model yang bergantung pada TTL kemungkinan besar gagal di jaringan dengan topologi lain, sesuai temuan studi "
          "lintas dataset [@cantone2024; @layeghy2023xai]. Keterbatasan lain: trafik berasal dari satu testbed tahun 2015 meskipun versi "
          "datasetnya terbaru; skor hanya dihitung dari satu pembagian data dengan satu seed; data latih menyimpang dari sebaran asli karena "
          "Benign dikurangi; dan semua model overfit ke data latih (macro-F1 latih 0,90 sampai 0,96 setelah tuning, dibanding sekitar 0,64 "
          "di data uji)."),
    ("h2", "Perbandingan dengan penelitian lain"),
    ("p", "Tabel {tab:literatur} menempatkan hasil ini di antara penelitian pada keluarga dataset "
          "yang sama. Macro-F1 0,646 berada di atas evaluasi bebas kebocoran pada v2 (0,56) dan jauh di atas studi GNN pada v3 (sekitar "
          "0,35). Skor ini setara dengan baseline Extra Trees dari pembuat dataset (sekitar 0,65), padahal baseline tersebut tidak "
          "menghapus duplikat. ALzaher dan AlJarullah melaporkan 0,71, tetapi dengan SMOTE pada pembagian acak tanpa penghapusan duplikat; "
          "tanpa SMOTE, Random Forest mereka mencapai 0,64, setara dengan hasil di sini. Perbandingan ini tetap harus dibaca hati-hati "
          "karena versi dataset, protokol, dan pembagian datanya berbeda."),
    ("tab", "literatur", "Perbandingan dengan penelitian lain pada keluarga NF-UNSW-NB15 (klasifikasi multikelas)",
     ["Studi", "Dataset", "Metode terbaik", "Protokol", "Macro-F1"],
     [["Sarhan et al. (2021)", "NF-UNSW-NB15-v2", "Extra Trees", "split 70/30, duplikat tidak dihapus", "≈0,65*"],
      ["ALzaher & AlJarullah (2025)", "NF-UNSW-NB15-v2", "XGBoost + SMOTE + PCA", "split acak 70/30, duplikat tidak dihapus", "0,71"],
      ["Iqbal (2026)", "NF-UNSW-NB15-v2", "XGBoost; R-GCN", "duplikat dihapus, 60/20/20, 3 seed", "0,56; 0,44"],
      ["Dai et al. (2026)", "NF-UNSW-NB15-v3", "GNN kontrastif temporal", "hanya weighted-F1 yang dilaporkan (0,97)", "≈0,35*"],
      ["Penelitian ini", "NF-UNSW-NB15-v3", "Extra Trees (GridSearch)", "duplikat dihapus, 70/15/15, paired bootstrap", "0,646"]],
     [3.5, 3.4, 3.3, 4.4, 1.7], "* Dihitung dari F1 per kelas yang dilaporkan di paper tersebut (Sarhan et al. Tabel 9, Dai et al. Tabel 7)."),
    ("h2", "Rekomendasi praktis"),
    ("p", "Karena enam model hasil tuning tidak bisa dibedakan skornya, pilihan sebaiknya didasarkan pada biaya. "
          "XGBoost hasil TPE (macro-F1 0,637) 16 kali lebih kecil dan hampir 3 kali lebih cepat dari Extra Trees terbaik, sehingga paling "
          "masuk akal untuk prototipe deteksi pada perangkat dengan sumber daya terbatas."),

    # ------------------------------------------------------------------ CONCLUSION
    ("h1", "Conclusion"),
    ("p", "Penelitian ini membandingkan 11 metode klasifikasi serangan jaringan 10 kelas pada NF-UNSW-NB15-v3 dengan protokol bebas "
          "kebocoran. Ensemble pohon yang di-tuning adalah pilihan terbaik: Extra Trees hasil GridSearch mencapai macro-F1 uji 0,646, "
          "dan lima model hasil tuning lainnya setara secara statistik. Metode hybrid dan GCN tidak mengungguli model klasik di bawah "
          "protokol yang sama; Autoencoder + XGBoost bahkan lebih rendah secara signifikan dari XGBoost biasa. Tuning menaikkan skor "
          "0,02 sampai 0,04, GridSearch dan TPE memberi hasil setara, dan cross-validation tidak memperbaiki skor uji meskipun sekitar 5 sampai "
          "6 kali lebih mahal. Batas skor terutama berasal dari data: jenis serangan yang tumpang tindih di ruang fitur NetFlow, label "
          "ambigu, dan artefak TTL. Delapan fitur IAT baru di v3 juga tidak menaikkan skor secara signifikan."),
    ("p", "Arah penelitian berikutnya yang paling menjanjikan adalah sebagai berikut:"),
    ("list", [
        "Klasifikasi hierarkis: memisahkan Benign dan serangan lebih dulu, lalu melatih model khusus untuk kelompok serangan yang "
        "saling tertukar (Exploits, Fuzzers, DoS, dan Backdoor), misalnya dengan pembelajaran cost-sensitive atau ensemble dinamis "
        "[@gupta2022; @ren2023].",
        "Evaluasi tanpa TTL dan lintas dataset untuk mengukur ketergantungan pada artefak testbed, serta pendekatan yang tahan pergeseran "
        "domain dan serangan zero-day [@layeghy2023di; @sarhan2023].",
        "GNN berbasis graf host yang tidak membocorkan identitas penyerang, termasuk varian temporal [@wu2025; @zhong2024].",
        "Penyederhanaan fitur, misalnya membuang fitur IAT minimum yang hampir konstan, dan penyajian penjelasan SHAP kepada analis "
        "keamanan saat model dipasang [@mohale2025; @gaspar2024].",
    ]),
]

REFERENSI_TAMBAHAN = []
