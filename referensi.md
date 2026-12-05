# Daftar Referensi Paper – Kelompok H

Topik: klasifikasi serangan jaringan 10 kelas pada NF-UNSW-NB15-v3 (11 metode termasuk hybrid dan graph-based, GridSearch vs TPE, CV vs tanpa CV).

**Cara verifikasi.** Setiap DOI di bawah sudah dicek langsung ke Crossref (paper jurnal atau prosiding) atau DataCite (preprint arXiv) pada 5 Desember 2026. Judul, penulis, venue, volume, halaman, dan tahun di bawah diambil otomatis dari metadata resmi itu, bukan diketik manual. Klik DOI untuk membuka halaman paper.

**Ringkasan:** 51 referensi dalam rentang 2022–2026 (47 jurnal/prosiding peer-reviewed + 4 preprint arXiv), ditambah 5 referensi pendukung di luar rentang (sumber dataset asli dan alat). Syarat UAS minimal 30 paper 2022–2026 sudah terpenuhi oleh paper peer-reviewed saja.

| Kelompok | Jumlah |
|---|---|
| A. Dataset NF-UNSW-NB15 dan fitur NetFlow | 7 |
| B. Jebakan evaluasi, kebocoran data, dan generalisasi | 9 |
| C. Klasifikasi multikelas UNSW-NB15 dan data timpang | 9 |
| D. Metode hybrid | 3 |
| E. Klasifikasi berbasis graf (GNN) | 13 |
| F. Model tabular, tuning hyperparameter, dan cross-validation | 6 |
| G. Explainability (SHAP, permutation importance) | 4 |

## A. Dataset NF-UNSW-NB15 dan fitur NetFlow

1. M. Luay, S. Layeghy, N. Noorbin, M. Sarhan, G. Kulatilleke, N. Moustafa, et al., "Time Matters: Temporal NetFlow Features for ML-Based Network Intrusion Detection," *IEEE Access*, vol. 14, pp. 66899-66913, 2026. doi: [10.1109/access.2026.3688204](https://doi.org/10.1109/access.2026.3688204)
   - *Relevansi:* Paper resmi dataset NF-UNSW-NB15-v3 yang kita pakai. Wajib dikutip di bagian Dataset.

2. M. Luay, S. Layeghy, S. Hosseininoorbin, M. Sarhan, N. Moustafa, and M. Portmann, "Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems," *arXiv preprint*, 2025. doi: [10.48550/arXiv.2503.04404](https://doi.org/10.48550/arXiv.2503.04404) **[preprint, belum peer-review]**
   - *Relevansi:* Versi awal paper dataset v3 (NF3): memperkenalkan fitur waktu (IAT) dan analisis temporalnya. Bisa dikutip saat membahas fitur IAT.

3. M. Sarhan, S. Layeghy, and M. Portmann, "Evaluating Standard Feature Sets Towards Increased Generalisability and Explainability of ML-Based Network Intrusion Detection," *Big Data Research*, vol. 30, art. 100359, 2022. doi: [10.1016/j.bdr.2022.100359](https://doi.org/10.1016/j.bdr.2022.100359)
   - *Relevansi:* Tim pembuat dataset menguji feature set NetFlow standar untuk generalisasi dan explainability. Pembanding untuk pemilihan fitur NetFlow.

4. M. Sarhan, S. Layeghy, N. Moustafa, M. Gallagher, and M. Portmann, "Feature extraction for machine learning-based intrusion detection in IoT networks," *Digital Communications and Networks*, vol. 10, no. 1, pp. 205-216, 2024. doi: [10.1016/j.dcan.2022.08.012](https://doi.org/10.1016/j.dcan.2022.08.012)
   - *Relevansi:* Membandingkan cara ekstraksi fitur (termasuk NetFlow) untuk IDS berbasis ML. Mendukung alasan memakai fitur NetFlow.

5. S. Fraihat, S. Makhadmeh, M. Awad, M. A. Al-Betar, and A. Al-Redhaei, "Intrusion detection system for large-scale IoT NetFlow networks using machine learning with modified Arithmetic Optimization Algorithm," *Internet of Things*, vol. 22, art. 100819, 2023. doi: [10.1016/j.iot.2023.100819](https://doi.org/10.1016/j.iot.2023.100819)
   - *Relevansi:* IDS berbasis ML pada data NetFlow skala besar. Contoh penelitian lain yang memakai dataset NetFlow.

6. I. Fosić, D. Žagar, K. Grgić, and V. Križanović, "Anomaly detection in NetFlow network traffic using supervised machine learning algorithms," *Journal of Industrial Information Integration*, vol. 33, art. 100466, 2023. doi: [10.1016/j.jii.2023.100466](https://doi.org/10.1016/j.jii.2023.100466)
   - *Relevansi:* Deteksi anomali pada trafik NetFlow dengan ML supervised. Pembanding metode di tinjauan pustaka.

7. M. Sarhan, S. Layeghy, M. Gallagher, and M. Portmann, "From zero-shot machine learning to zero-day attack detection," *International Journal of Information Security*, vol. 22, no. 4, pp. 947-959, 2023. doi: [10.1007/s10207-023-00676-0](https://doi.org/10.1007/s10207-023-00676-0)
   - *Relevansi:* Tim pembuat dataset menguji deteksi serangan yang belum pernah dilihat model (zero-day) pada dataset NetFlow. Bahan untuk bagian penelitian selanjutnya.

## B. Jebakan evaluasi, kebocoran data, dan generalisasi

8. D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, et al., "Pitfalls in Machine Learning for Computer Security," *Communications of the ACM*, vol. 67, no. 11, pp. 104-112, 2024. doi: [10.1145/3643456](https://doi.org/10.1145/3643456)
   - *Relevansi:* Daftar jebakan umum ML di keamanan siber, termasuk spurious correlation dan kebocoran data. Dasar untuk membahas artefak TTL dan IP di EDA.

9. G. Apruzzese, P. Laskov, and J. Schneider, "SoK: Pragmatic Assessment of Machine Learning for Network Intrusion Detection," *2023 IEEE 8th European Symposium on Security and Privacy (EuroS&P)*, pp. 592-614, 2023. doi: [10.1109/eurosp57164.2023.00042](https://doi.org/10.1109/eurosp57164.2023.00042)
   - *Relevansi:* SoK tentang cara menilai ML untuk NIDS secara realistis. Mendukung pilihan macro-F1 dan evaluasi yang jujur.

10. G. Apruzzese, P. Laskov, E. Montes de Oca, W. Mallouli, L. Brdalo Rapa, A. V. Grammatopoulos, et al., "The Role of Machine Learning in Cybersecurity," *Digital Threats: Research and Practice*, vol. 4, no. 1, pp. 1-38, 2023. doi: [10.1145/3545574](https://doi.org/10.1145/3545574)
   - *Relevansi:* Tinjauan peran ML di keamanan siber beserta keterbatasannya. Bisa dipakai di Pendahuluan.

11. S. Kapoor, and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, art. 100804, 2023. doi: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
   - *Relevansi:* Kebocoran data (termasuk duplikat antara data latih dan uji) sebagai penyebab hasil ML terlalu optimis. Dasar penghapusan duplikat sebelum split.

12. R. Flood, G. Engelen, D. Aspinall, and L. Desmet, "Bad Design Smells in Benchmark NIDS Datasets," *2024 IEEE 9th European Symposium on Security and Privacy (EuroS&amp;P)*, pp. 658-675, 2024. doi: [10.1109/eurosp60621.2024.00042](https://doi.org/10.1109/eurosp60621.2024.00042)
   - *Relevansi:* Cacat desain pada dataset benchmark NIDS. Mendukung temuan EDA soal IP, TTL, dan pola waktu yang menjadi jalan pintas.

13. M. Lanvin, P. F. Gimenez, Y. Han, F. Majorczyk, L. Mé, and É. Totel, "Errors in the CICIDS2017 Dataset and the Significant Differences in Detection Performances It Makes," *Lecture Notes in Computer Science*, pp. 18-33, 2023. doi: [10.1007/978-3-031-31108-6_2](https://doi.org/10.1007/978-3-031-31108-6_2)
   - *Relevansi:* Kesalahan label pada dataset IDS populer dan dampaknya ke skor deteksi. Pembanding untuk temuan label ambigu di EDA.

14. M. Cantone, C. Marrocco, and A. Bria, "Machine Learning in Network Intrusion Detection: A Cross-Dataset Generalization Study," *IEEE Access*, vol. 12, pp. 144489-144508, 2024. doi: [10.1109/access.2024.3472907](https://doi.org/10.1109/access.2024.3472907)
   - *Relevansi:* Studi generalisasi model NIDS antar dataset. Mendukung keterbatasan: model belum diuji di jaringan lain.

15. S. Layeghy, and M. Portmann, "Explainable Cross-domain Evaluation of ML-based Network Intrusion Detection Systems," *Computers and Electrical Engineering*, vol. 108, art. 108692, 2023. doi: [10.1016/j.compeleceng.2023.108692](https://doi.org/10.1016/j.compeleceng.2023.108692)
   - *Relevansi:* Evaluasi lintas domain NIDS berbasis ML dengan explainability. Pendukung tambahan untuk bagian keterbatasan dan penelitian selanjutnya.

16. S. Layeghy, M. Baktashmotlagh, and M. Portmann, "DI-NIDS: Domain invariant network intrusion detection system," *Knowledge-Based Systems*, vol. 273, art. 110626, 2023. doi: [10.1016/j.knosys.2023.110626](https://doi.org/10.1016/j.knosys.2023.110626)
   - *Relevansi:* NIDS yang dirancang tahan terhadap pergeseran domain antar jaringan. Ide untuk penelitian selanjutnya.

## C. Klasifikasi multikelas UNSW-NB15 dan data timpang

17. M. Bacevicius, and A. Paulauskaite-Taraseviciene, "Machine Learning Algorithms for Raw and Unbalanced Intrusion Detection Data in a Multi-Class Classification Problem," *Applied Sciences*, vol. 13, no. 12, art. 7328, 2023. doi: [10.3390/app13127328](https://doi.org/10.3390/app13127328)
   - *Relevansi:* Klasifikasi multikelas pada data IDS mentah dan timpang. Pembanding langsung untuk setup kita.

18. S. More, M. Idrissi, H. Mahmoud, and A. T. Asyhari, "Enhanced Intrusion Detection Systems Performance with UNSW-NB15 Data Analysis," *Algorithms*, vol. 17, no. 2, art. 64, 2024. doi: [10.3390/a17020064](https://doi.org/10.3390/a17020064)
   - *Relevansi:* Analisis data UNSW-NB15 dan kinerja ML di atasnya. Pembanding di tinjauan pustaka.

19. F. J. ALzaher, and A. AlJarullah, "Intrusion Detection Using Machine Learning and Deep Learning," *International Journal of Advanced Computer Science and Applications*, vol. 16, no. 8, 2025. doi: [10.14569/ijacsa.2025.0160844](https://doi.org/10.14569/ijacsa.2025.0160844)
   - *Relevansi:* ML dan DL pada NF-UNSW-NB15-v2, macro-F1 multikelas terbaik 0,71 (XGBoost, dengan SMOTE). Pembanding hasil di bagian Pembahasan.

20. Y. Yang, Y. Gu, and Y. Yan, "Machine Learning-Based Intrusion Detection for Rare-Class Network Attacks," *Electronics*, vol. 12, no. 18, art. 3911, 2023. doi: [10.3390/electronics12183911](https://doi.org/10.3390/electronics12183911)
   - *Relevansi:* IDS untuk kelas serangan langka. Sejalan dengan masalah kelas kecil kita (Worms, Analysis).

21. A. Abdelkhalek, and M. Mashaly, "Addressing the class imbalance problem in network intrusion detection systems using data resampling and deep learning," *The Journal of Supercomputing*, vol. 79, no. 10, pp. 10611-10644, 2023. doi: [10.1007/s11227-023-05073-x](https://doi.org/10.1007/s11227-023-05073-x)
   - *Relevansi:* Penanganan data timpang di NIDS dengan resampling dan deep learning. Dasar pembahasan class imbalance.

22. N. Gupta, V. Jindal, and P. Bedi, "CSE-IDS: Using cost-sensitive deep learning and ensemble algorithms to handle class imbalance in network-based intrusion detection systems," *Computers & Security*, vol. 112, art. 102499, 2022. doi: [10.1016/j.cose.2021.102499](https://doi.org/10.1016/j.cose.2021.102499)
   - *Relevansi:* Deep learning cost-sensitive dan ensemble untuk data timpang di NIDS. Pendukung pemakaian class_weight=balanced.

23. H. Ren, Y. Tang, W. Dong, S. Ren, and L. Jiang, "DUEN: Dynamic ensemble handling class imbalance in network intrusion detection," *Expert Systems with Applications*, vol. 229, art. 120420, 2023. doi: [10.1016/j.eswa.2023.120420](https://doi.org/10.1016/j.eswa.2023.120420)
   - *Relevansi:* Ensemble dinamis untuk data timpang di NIDS. Pembanding pendekatan penanganan kelas kecil.

24. V. Shanmugam, R. Razavi-Far, and E. Hallaji, "Addressing Class Imbalance in Intrusion Detection: A Comprehensive Evaluation of Machine Learning Approaches," *Electronics*, vol. 14, no. 1, art. 69, 2024. doi: [10.3390/electronics14010069](https://doi.org/10.3390/electronics14010069)
   - *Relevansi:* Evaluasi berbagai pendekatan ML untuk data timpang di IDS. Pendukung pembahasan pilihan metrik dan class weight.

25. A. Thakkar, and R. Lohiya, "Fusion of statistical importance for feature selection in Deep Neural Network-based Intrusion Detection System," *Information Fusion*, vol. 90, pp. 353-363, 2023. doi: [10.1016/j.inffus.2022.09.026](https://doi.org/10.1016/j.inffus.2022.09.026)
   - *Relevansi:* Seleksi fitur berbasis kepentingan statistik untuk IDS berbasis DNN. Pembanding untuk analisis fitur Tahap 8.

## D. Metode hybrid

26. A. Halbouni, T. S. Gunawan, M. H. Habaebi, M. Halbouni, M. Kartiwi, and R. Ahmad, "CNN-LSTM: Hybrid Deep Neural Network for Network Intrusion Detection System," *IEEE Access*, vol. 10, pp. 99837-99849, 2022. doi: [10.1109/access.2022.3206425](https://doi.org/10.1109/access.2022.3206425)
   - *Relevansi:* Model hybrid CNN-LSTM untuk NIDS. Rujukan utama untuk metode hybrid CNN-LSTM kita.

27. A. Thaljaoui, "Intelligent network intrusion detection system using optimized deep CNN-LSTM with UNSW-NB15," *International Journal of Information Technology*, 2025. doi: [10.1007/s41870-025-02416-0](https://doi.org/10.1007/s41870-025-02416-0)
   - *Relevansi:* CNN-LSTM yang dioptimasi pada UNSW-NB15. Pembanding langsung untuk CNN-LSTM kita.

28. S. A. Hussein, and S. R. Répás, "A Hybrid Intrusion Detection Framework Using Deep Autoencoder and Machine Learning Models," *AI*, vol. 7, no. 2, art. 39, 2026. doi: [10.3390/ai7020039](https://doi.org/10.3390/ai7020039)
   - *Relevansi:* Framework hybrid deep autoencoder dan model ML untuk IDS. Rujukan untuk metode Autoencoder + XGBoost kita.

## E. Klasifikasi berbasis graf (GNN)

29. W. W. Lo, S. Layeghy, M. Sarhan, M. Gallagher, and M. Portmann, "E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT," *NOMS 2022-2022 IEEE/IFIP Network Operations and Management Symposium*, pp. 1-9, 2022. doi: [10.1109/noms54207.2022.9789878](https://doi.org/10.1109/noms54207.2022.9789878)
   - *Relevansi:* E-GraphSAGE, GNN berbasis edge yang diuji pada dataset NetFlow. Rujukan utama metode graph-based.

30. E. Caville, W. W. Lo, S. Layeghy, and M. Portmann, "Anomal-E: A self-supervised network intrusion detection system based on graph neural networks," *Knowledge-Based Systems*, vol. 258, art. 110030, 2022. doi: [10.1016/j.knosys.2022.110030](https://doi.org/10.1016/j.knosys.2022.110030)
   - *Relevansi:* Anomal-E, NIDS self-supervised berbasis GNN pada data NetFlow.

31. D. Pujol-Perich, J. Suarez-Varela, A. Cabellos-Aparicio, and P. Barlet-Ros, "Unveiling the potential of Graph Neural Networks for robust Intrusion Detection," *ACM SIGMETRICS Performance Evaluation Review*, vol. 49, no. 4, pp. 111-117, 2022. doi: [10.1145/3543146.3543171](https://doi.org/10.1145/3543146.3543171)
   - *Relevansi:* Menunjukkan potensi GNN untuk NIDS yang tahan gangguan. Latar belakang pemilihan metode graf.

32. T. Bilot, N. E. Madhoun, K. A. Agha, and A. Zouaoui, "Graph Neural Networks for Intrusion Detection: A Survey," *IEEE Access*, vol. 11, pp. 49114-49139, 2023. doi: [10.1109/access.2023.3275789](https://doi.org/10.1109/access.2023.3275789)
   - *Relevansi:* Survei GNN untuk deteksi intrusi. Bahan tinjauan pustaka metode graf.

33. M. Zhong, M. Lin, C. Zhang, and Z. Xu, "A survey on graph neural networks for intrusion detection systems: Methods, trends and challenges," *Computers & Security*, vol. 141, art. 103821, 2024. doi: [10.1016/j.cose.2024.103821](https://doi.org/10.1016/j.cose.2024.103821)
   - *Relevansi:* Survei GNN untuk IDS: metode, tren, dan tantangan. Bahan tinjauan pustaka dan penelitian selanjutnya.

34. T. Altaf, X. Wang, W. Ni, R. P. Liu, and R. Braun, "NE-GConv: A lightweight node edge graph convolutional network for intrusion detection," *Computers & Security*, vol. 130, art. 103285, 2023. doi: [10.1016/j.cose.2023.103285](https://doi.org/10.1016/j.cose.2023.103285)
   - *Relevansi:* NE-GConv, GCN ringan berbasis node dan edge untuk deteksi intrusi. Pembanding GCN kita.

35. W. W. Lo, G. Kulatilleke, M. Sarhan, S. Layeghy, and M. Portmann, "XG-BoT: An explainable deep graph neural network for botnet detection and forensics," *Internet of Things*, vol. 22, art. 100747, 2023. doi: [10.1016/j.iot.2023.100747](https://doi.org/10.1016/j.iot.2023.100747)
   - *Relevansi:* XG-BoT, GNN yang explainable untuk deteksi botnet.

36. R. Xu, G. Wu, W. Wang, X. Gao, A. He, and Z. Zhang, "Applying self-supervised learning to network intrusion detection for network flows with graph neural network," *Computer Networks*, vol. 248, art. 110495, 2024. doi: [10.1016/j.comnet.2024.110495](https://doi.org/10.1016/j.comnet.2024.110495)
   - *Relevansi:* Self-supervised learning dengan GNN untuk aliran jaringan (network flows).

37. D. H. Tran, and M. Park, "FN-GNN: A Novel Graph Embedding Approach for Enhancing Graph Neural Networks in Network Intrusion Detection Systems," *Applied Sciences*, vol. 14, no. 16, art. 6932, 2024. doi: [10.3390/app14166932](https://doi.org/10.3390/app14166932)
   - *Relevansi:* FN-GNN, embedding graf baru untuk GNN di NIDS. Pembanding cara membangun graf.

38. P. Deng, and Y. Huang, "Edge-featured multi-hop attention graph neural network for intrusion detection system," *Computers & Security*, vol. 148, art. 104132, 2025. doi: [10.1016/j.cose.2024.104132](https://doi.org/10.1016/j.cose.2024.104132)
   - *Relevansi:* GNN dengan attention multi-hop berbasis fitur edge untuk IDS.

39. C. Wu, J. Sun, J. Chen, M. Alazab, Y. Liu, and Y. Xiang, "TCG-IDS: Robust Network Intrusion Detection via Temporal Contrastive Graph Learning," *IEEE Transactions on Information Forensics and Security*, vol. 20, pp. 1475-1486, 2025. doi: [10.1109/tifs.2025.3530702](https://doi.org/10.1109/tifs.2025.3530702)
   - *Relevansi:* TCG-IDS, graph contrastive learning temporal untuk NIDS. Muncul sebagai baseline pada NF-UNSW-NB15-v3 di paper Dai dkk.

40. J. Dai, G. Wu, J. Li, W. Wang, A. He, and X. Xiao, "Timestamp-Aware Spatio-Temporal Graph Contrastive Learning for Network Intrusion Detection," *arXiv preprint*, 2026. doi: [10.48550/arXiv.2606.17109](https://doi.org/10.48550/arXiv.2606.17109) **[preprint, belum peer-review]**
   - *Relevansi:* Graph contrastive learning yang memakai stempel waktu, diuji pada NF-UNSW-NB15-v3. Macro-F1 multikelasnya sekitar 0,35 (dihitung dari F1 per kelas di Tabel 7). Pembanding utama di dataset yang sama.

41. Z. Iqbal, "Leakage-free evaluation of residual graph convolutional networks for network intrusion detection," *arXiv preprint*, 2026. doi: [10.48550/arXiv.2611.04660](https://doi.org/10.48550/arXiv.2611.04660) **[preprint, belum peer-review]**
   - *Relevansi:* Evaluasi residual GCN yang bebas kebocoran pada NF-UNSW-NB15-v2. Duplikat dibuang, macro-F1 multikelas 0,44 (R-GCN) sampai 0,56 (XGBoost). Pembanding protokol evaluasi yang paling mirip dengan kita.

## F. Model tabular, tuning hyperparameter, dan cross-validation

42. R. Shwartz-Ziv, and A. Armon, "Tabular data: Deep learning is not all you need," *Information Fusion*, vol. 81, pp. 84-90, 2022. doi: [10.1016/j.inffus.2021.11.011](https://doi.org/10.1016/j.inffus.2021.11.011)
   - *Relevansi:* Pada data tabular, deep learning belum tentu lebih baik dari gradient boosting. Menjelaskan kenapa XGBoost dan model pohon unggul di eksperimen kita.

43. L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?," *Advances in Neural Information Processing Systems 35*, pp. 507-520, 2022. doi: [10.52202/068431-0037](https://doi.org/10.52202/068431-0037)
   - *Relevansi:* Kenapa model berbasis pohon masih mengalahkan deep learning pada data tabular. Pendukung utama temuan bahwa ensemble pohon mengalahkan MLP, CNN-LSTM, dan GCN.

44. B. Bischl, M. Binder, M. Lang, T. Pielok, J. Richter, S. Coors, et al., "Hyperparameter optimization: Foundations, algorithms, best practices, and open challenges," *WIREs Data Mining and Knowledge Discovery*, vol. 13, no. 2, art. e1484, 2023. doi: [10.1002/widm.1484](https://doi.org/10.1002/widm.1484)
   - *Relevansi:* Tinjauan lengkap optimasi hyperparameter: grid search, random search, dan Bayesian optimization. Dasar teori Tahap 4-5.

45. S. Watanabe, "Tree-Structured Parzen Estimator: Understanding Its Algorithm Components and Their Roles for Better Empirical Performance," *arXiv preprint*, 2023. doi: [10.48550/arXiv.2304.11127](https://doi.org/10.48550/arXiv.2304.11127) **[preprint, belum peer-review]**
   - *Relevansi:* Penjelasan rinci algoritma TPE yang dipakai Optuna. Dasar metode TPE kita.

46. D. Kilichev, and W. Kim, "Hyperparameter Optimization for 1D-CNN-Based Network Intrusion Detection Using GA and PSO," *Mathematics*, vol. 11, no. 17, art. 3724, 2023. doi: [10.3390/math11173724](https://doi.org/10.3390/math11173724)
   - *Relevansi:* Optimasi hyperparameter untuk NIDS berbasis CNN. Contoh pembanding tuning di domain yang sama.

47. S. Bates, T. Hastie, and R. Tibshirani, "Cross-Validation: What Does It Estimate and How Well Does It Do It?," *Journal of the American Statistical Association*, vol. 119, no. 546, pp. 1434-1445, 2023. doi: [10.1080/01621459.2023.2197686](https://doi.org/10.1080/01621459.2023.2197686)
   - *Relevansi:* Apa yang sebenarnya diestimasi oleh cross-validation dan seberapa akurat. Dasar teori perbandingan CV dan tanpa CV (Tahap 5c).

## G. Explainability (SHAP, permutation importance)

48. D. Gaspar, P. Silva, and C. Silva, "Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron," *IEEE Access*, vol. 12, pp. 30164-30175, 2024. doi: [10.1109/access.2024.3368377](https://doi.org/10.1109/access.2024.3368377)
   - *Relevansi:* Penerapan LIME dan SHAP pada IDS. Rujukan untuk analisis SHAP di Tahap 8.

49. O. Arreche, T. R. Guntur, J. W. Roberts, and M. Abdallah, "E-XAI: Evaluating Black-Box Explainable AI Frameworks for Network Intrusion Detection," *IEEE Access*, vol. 12, pp. 23954-23988, 2024. doi: [10.1109/access.2024.3365140](https://doi.org/10.1109/access.2024.3365140)
   - *Relevansi:* Evaluasi beberapa framework XAI black-box untuk NIDS. Pendukung metode SHAP dan permutation importance.

50. P. Barnard, N. Marchetti, and L. A. DaSilva, "Robust Network Intrusion Detection Through Explainable Artificial Intelligence (XAI)," *IEEE Networking Letters*, vol. 4, no. 3, pp. 167-171, 2022. doi: [10.1109/lnet.2022.3186589](https://doi.org/10.1109/lnet.2022.3186589)
   - *Relevansi:* NIDS yang robust dengan bantuan XAI. Pendukung pemakaian explainability.

51. V. Z. Mohale, and I. C. Obagbuwa, "A systematic review on the integration of explainable artificial intelligence in intrusion detection systems to enhancing transparency and interpretability in cybersecurity," *Frontiers in Artificial Intelligence*, vol. 8, art. 1526221, 2025. doi: [10.3389/frai.2025.1526221](https://doi.org/10.3389/frai.2025.1526221)
   - *Relevansi:* Tinjauan sistematis XAI di IDS. Bahan tinjauan pustaka bagian explainability.

## Referensi pendukung di luar rentang 2022–2026

Tidak dihitung untuk syarat 30 paper, tetapi sebaiknya tetap dikutip karena merupakan sumber dataset dan alat yang dipakai.

52. N. Moustafa, and J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," *2015 Military Communications and Information Systems Conference (MilCIS)*, pp. 1-6, 2015. doi: [10.1109/milcis.2015.7348942](https://doi.org/10.1109/milcis.2015.7348942)
   - *Relevansi:* Sumber asli trafik UNSW-NB15 yang dikonversi ke NetFlow. Perlu dikutip walau terbit 2015.

53. M. Sarhan, S. Layeghy, and M. Portmann, "Towards a Standard Feature Set for Network Intrusion Detection System Datasets," *Mobile Networks and Applications*, vol. 27, no. 1, pp. 357-370, 2021. doi: [10.1007/s11036-021-01843-0](https://doi.org/10.1007/s11036-021-01843-0)
   - *Relevansi:* Paper resmi NF-UNSW-NB15-v2 dan feature set NetFlow standar. Terbit online 2021, cetak 2022.

54. A. Thakkar, and R. Lohiya, "A survey on intrusion detection system: feature selection, model, performance measures, application perspective, challenges, and future research directions," *Artificial Intelligence Review*, vol. 55, no. 1, pp. 453-563, 2021. doi: [10.1007/s10462-021-10037-9](https://doi.org/10.1007/s10462-021-10037-9)
   - *Relevansi:* Survei IDS: seleksi fitur, model, dan metrik. Terbit online 2021, cetak 2022.

55. T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 2623-2631, 2019. doi: [10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)
   - *Relevansi:* Library Optuna yang dipakai untuk TPE. Dikutip sebagai alat.

56. T. Chen, and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785-794, 2016. doi: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
   - *Relevansi:* Algoritma XGBoost. Dikutip sebagai alat.

## Catatan pemakaian

- Preprint arXiv boleh dikutip, tetapi beri label preprint. Kalau dosen hanya menerima paper peer-reviewed, keempat preprint bisa dibuang dan jumlahnya tetap di atas 30.
- Ringkasan relevansi ditulis berdasarkan judul dan abstrak. Sebelum mengutip klaim spesifik (angka, metode), baca bagian yang relevan dari paper aslinya.
- Angka macro-F1 dari Dai dkk. (≈0,35) dihitung sendiri dari F1 per kelas di Tabel 7 paper tersebut. Di paper kita tulis "dihitung dari Tabel 7".
- Format sitasi di atas mengikuti gaya IEEE. Untuk gaya lain (APA dan sebagainya), metadatanya bisa diambil ulang lewat DOI.
