# Toxic Comment Classification using RoBERTa

**Nama:** Ibrahim Ferel  
**NRP:** 5025241049

## Overview

Proyek ini berisi implementasi end-to-end untuk klasifikasi komentar berbahaya ke dalam 3 kategori:

- `Threat`
- `Insult`
- `Sexual Harassment`

Notebook ini dibuat untuk menyelesaikan kompetisi klasifikasi toxic comment, di mana komentar pada data uji harus diprediksi ke dalam salah satu kelas di atas. Data kompetisi juga dibuat lebih realistis karena mengandung variasi bahasa internet modern, seperti slang, emoji, dan leetspeak, sehingga model tidak hanya bergantung pada teks baku.

Pendekatan utama yang digunakan adalah **RoBERTa-base** dengan tahapan preprocessing khusus untuk menangani teks berisik, kemudian fine-tuning model untuk klasifikasi tiga kelas.

## Struktur File

Repositori ini saat ini terdiri dari satu notebook utama:

- `dl_kcv.ipynb` — notebook pengembangan model, mulai dari loading data, preprocessing, training, evaluasi, hingga pembuatan file submission.

File data yang diasumsikan tersedia di direktori kerja yang sama:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

## Deskripsi Data

### `train.csv`
Berisi data latih dengan kolom utama:

- `id`
- `Toxic Comment`
- `Classification`

Kolom `Classification` adalah label target yang digunakan untuk training model.

### `test.csv`
Berisi data uji dengan kolom:

- `id`
- `Toxic Comment`

Label tidak tersedia di file ini, sehingga model harus memprediksi kelas yang sesuai.

### `sample_submission.csv`
Berisi contoh format file submission yang benar.

Format yang diminta kompetisi adalah:

```text
id	Classification
1	Threat
2	Insult
3	Sexual Harassment
```

## Pendekatan yang Digunakan

Notebook ini mengikuti alur berikut:

1. Memuat data training dan testing.
2. Melakukan text normalization untuk menangani leetspeak, emoji, dan noise teks lainnya.
3. Mengubah label kategorikal menjadi angka dengan `LabelEncoder`.
4. Membagi data menjadi train dan validation dengan stratifikasi.
5. Melakukan tokenisasi menggunakan tokenizer dari `roberta-base`.
6. Membuat custom PyTorch `Dataset`.
7. Melakukan fine-tuning model `RobertaForSequenceClassification` untuk 3 kelas.
8. Mengevaluasi model menggunakan accuracy, weighted F1-score, classification report, dan confusion matrix.
9. Membuat file `submission.csv` dari prediksi test set.

## Text Preprocessing

Karena data kompetisi mengandung teks yang tidak selalu bersih, notebook ini menambahkan preprocessing yang lebih spesifik dibanding pipeline standar.

### 1. Leetspeak Conversion

Beberapa karakter angka atau simbol diubah ke huruf aslinya agar kata lebih mudah dikenali model.

Contoh mapping yang digunakan:

- `@ -> a`
- `3 -> e`
- `0 -> o`
- `1 -> i`
- `$ -> s`
- `4 -> a`
- `5 -> s`
- `7 -> t`

Langkah ini membantu menangkap variasi seperti penulisan yang sengaja dimodifikasi untuk menghindari filter.

### 2. Emoji Expansion

Notebook memakai kamus emoji custom untuk mengubah emoji menjadi token teks yang lebih deskriptif.

Contoh:

- `💀` menjadi konteks seperti `death threat negative`
- `🔪` menjadi konteks seperti `knife violence threat`
- `🍆` menjadi konteks seperti `sexual explicit suggestive`
- `🤡` menjadi konteks seperti `clown insult mocking`

Pendekatan ini penting karena emoji sering membawa sinyal semantik yang kuat pada komentar toxic.

### 3. Cleaning Text

Setelah ekspansi emoji dan leetspeak, teks dibersihkan dengan tahapan berikut:

- diubah ke lowercase
- menghapus URL
- menghapus mention seperti `@user`
- menghapus simbol `#` tetapi mempertahankan kata setelahnya
- menghapus tanda baca dan karakter non-alfanumerik
- menghapus angka
- merapikan spasi berlebih

Hasil akhirnya adalah teks yang lebih konsisten untuk masuk ke model transformer.

## Label Processing

Label target pada kolom `Classification` di-encode menggunakan `LabelEncoder`.

Proses ini mengubah label kategori menjadi integer agar bisa dipakai pada training model klasifikasi.

Setelah itu, data dibagi menjadi:

- **80% train**
- **20% validation**

Pembagian dilakukan dengan `stratify` supaya proporsi kelas tetap terjaga pada train dan validation set.

## Model

Model utama yang digunakan adalah:

- **`roberta-base`**

Untuk tugas klasifikasi, notebook memakai:

- `RobertaTokenizer`
- `RobertaForSequenceClassification`

Konfigurasi model diset untuk **3 label kelas** sesuai dengan kategori kompetisi.

### Kenapa RoBERTa?

RoBERTa cocok untuk teks toxic karena:

- kuat untuk memahami konteks kalimat
- lebih tahan terhadap variasi bahasa alami dibanding pendekatan token klasik
- dapat menangkap pola semantik yang lebih kompleks
- relevan untuk teks yang mengandung slang, emoji, dan bentuk kata yang dimodifikasi

## Tokenization dan Dataset

Notebook membuat custom dataset class berbasis PyTorch.

### Parameter tokenisasi

- `MAX_LEN = 128`
- padding: `max_length`
- truncation: aktif
- output tensor: PyTorch tensor

Setiap teks diubah menjadi:

- `input_ids`
- `attention_mask`
- `labels` untuk data train/validation

Custom dataset ini dipakai untuk:

- `train_dataset`
- `val_dataset`
- `test_dataset`

## Training Setup

Training dilakukan menggunakan Hugging Face `Trainer`.

### Hyperparameter yang digunakan

- `num_train_epochs = 4`
- `per_device_train_batch_size = 16`
- `per_device_eval_batch_size = 16`
- `warmup_steps = 500`
- `weight_decay = 0.01`
- `logging_steps = 100`
- `eval_strategy = 'epoch'`
- `save_strategy = 'epoch'`
- `load_best_model_at_end = True`
- `metric_for_best_model = 'accuracy'`
- `seed = 42`

### Metrik Evaluasi

Notebook menghitung:

- `accuracy`
- `weighted F1-score`

Selain itu, hasil validasi juga dianalisis dengan:

- `classification_report`
- `confusion_matrix`

## Evaluasi Model

Setelah training, model dievaluasi pada validation set.

Alur evaluasi yang dilakukan:

1. `trainer.evaluate()` untuk mengambil accuracy dan F1-score.
2. `trainer.predict(val_dataset)` untuk mendapatkan prediksi kelas.
3. `classification_report` untuk melihat performa per kelas.
4. `confusion_matrix` untuk melihat distribusi kesalahan prediksi.

Bagian ini membantu melihat apakah model cenderung bingung antara kelas tertentu, misalnya antara `Insult` dan kategori toxic lain yang mirip secara konteks.

## Submission

Prediksi pada test set dilakukan dengan langkah berikut:

1. Jalankan `trainer.predict(test_dataset)`.
2. Ambil label hasil prediksi dengan `argmax`.
3. Balikkan integer label ke nama kelas asli menggunakan `inverse_transform`.
4. Bentuk dataframe submission dengan kolom:
   - `id`
   - `Classification`
5. Simpan sebagai `submission.csv`.

## Cara Menjalankan Notebook

Pastikan file berikut tersedia di direktori yang sama:

- `dl_kcv.ipynb`
- `train.csv`
- `test.csv`
- `sample_submission.csv`

Lalu jalankan notebook dari atas ke bawah.

### Dependensi utama

Notebook menggunakan library berikut:

- `pandas`
- `scikit-learn`
- `tensorflow` untuk utilitas preprocessing yang diimpor di awal
- `transformers`
- `torch`
- `numpy`

Jika environment belum memiliki paket transformer dan torch, instal terlebih dahulu sebelum menjalankan training.

## Catatan Implementasi

- Notebook menggunakan pendekatan berbasis transformer, bukan model statistik klasik.
- Preprocessing emoji dan leetspeak adalah bagian penting karena kompetisi ini memang dirancang untuk menguji ketahanan model terhadap bypass text filter.
- File notebook saat ini belum menunjukkan hasil eksekusi sel di dalam repository, sehingga metrik final perlu dijalankan langsung untuk mendapatkan angka validasi aktual.

## Output Akhir

Output utama dari proyek ini adalah file:

- `submission.csv`

File ini siap diunggah ke platform kompetisi selama mengikuti format yang diminta.

## Ringkasan Alur Kerja

1. Load data.
2. Normalize teks.
3. Encode label.
4. Split train/validation.
5. Tokenize dengan RoBERTa.
6. Buat dataset PyTorch.
7. Fine-tune model.
8. Evaluasi performa.
9. Generate submission.

## Author

Ibrahim Ferel  
NRP: 5025241049
