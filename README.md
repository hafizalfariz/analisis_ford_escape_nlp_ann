# Project Title

> Analisis Keluhan Pelanggan Ford Escape Menggunakan NLP dan Artificial Neural Network untuk Klasifikasi Komponen Bermasalah

## Repository Outline

1. README.md / description.md - General project overview and documentation
2. P2G7_hafiz_alfariz.ipynb - Main notebook: data loading, cleaning, EDA, modeling, evaluation, and conclusion
3. ford_escape_complaints.csv - Raw dataset (Kaggle: NHTSA Complaints, filtered for Ford Escape)
4. final_glove_best_model.keras - Final best model (GloVe + ANN)
5. gru_glove_best_model.keras - GRU + GloVe best model
6. gru_glove_improved_model.keras - Improved GRU + GloVe model
7. gru_simple_glove_model.keras - Simple GRU + GloVe model (used for inference)
8. tokenizer.pkl - Tokenizer for text preprocessing
9. label_mapping.json - Mapping label to index
10. y_train_aug.npy - Augmented label array (for class distribution)
11. url.txt - Reference or deployment URL
12. P2G7_hafiz_alfariz_inference.ipynb - Notebook for model inference and demo
13. deployment:
> - src/eda.py - EDA script for deployment
> - src/prediction.py - Prediction pipeline for deployment
> - src/streamlit_app.py - Streamlit app for web deployment
> - src/ford_escape_complaints_clean.csv - Cleaned dataset for deployment
> - src/gru_simple_glove_model.keras - Model for deployment
> - src/tokenizer.pkl - Tokenizer for deployment
> - src/label_mapping.json - Label mapping for deployment
> - src/y_train_aug.npy - Label array for deployment
> - src/logo.jpg - Logo for deployment UI
> - requirements.txt - Python dependencies for deployment
> - Dockerfile - For containerized deployment
14. image: screenshoot homepage and prediction page huggingface

## Problem Background
`Industri otomotif menghadapi tantangan dalam menangani keluhan pelanggan secara efisien, khususnya untuk model populer seperti Ford Escape. Banyaknya data keluhan yang masuk membuat proses klasifikasi komponen bermasalah menjadi lambat dan rawan bias manusia. Proyek ini bertujuan membangun model klasifikasi otomatis berbasis NLP dan Artificial Neural Network untuk mengidentifikasi komponen bermasalah dari teks keluhan pelanggan, sehingga dapat mempercepat penanganan dan meningkatkan layanan purna jual.`

## Project Output
> - Model machine learning (GRU + GloVe) untuk klasifikasi komponen bermasalah berdasarkan keluhan pelanggan Ford Escape.
> - Pipeline preprocessing dan inference siap digunakan pada data baru.
> - Analisis distribusi keluhan, komponen utama, dan performa model pada kelas mayoritas/minoritas.
> - Visualisasi EDA, distribusi label, dan evaluasi model.
> - Deployment aplikasi prediksi berbasis Streamlit (siap di-deploy ke Hugging Face/Cloud).

## Data
> - Source: Kaggle - NHTSA Complaints (filtered for Ford Escape)
> - Size: >2000 rows, 10+ columns (setelah cleaning)
> - Features: summary (teks keluhan), components (target), manufacturer, model year, dll.
> - Target: Komponen bermasalah (multi-class, 13 kategori utama)
> - Missing Values: Sudah ditangani (drop/clean)
> - Duplicates: Sudah dihapus
> - Format: Teks (summary), kategori (components), numerik (tahun, dsb)

## Method
> - NLP Preprocessing: stopwords, lemmatization, custom stopwords otomotif, negation handling
> - Embedding: GloVe pre-trained word vectors
> - Model: GRU (Gated Recurrent Unit) + Dense ANN
> - Augmentasi: Oversampling kelas minoritas
> - Evaluasi: Akurasi, F1-score, confusion matrix, distribusi prediksi
> - Deployment: Streamlit, Docker

## Stacks
> - Python 3.x
> - Jupyter Notebook
> - Pandas, NumPy, Matplotlib, Seaborn
> - TensorFlow, Keras
> - NLTK (text preprocessing)
> - Streamlit (deployment)
> - Docker (containerization)

## Reference
> Kaggle Dataset (NHTSA Complaints)
> Ford Escape official documentation
> NLP & Deep Learning best practices
> Hactiv8 FTDS materials
> Wikipedia, automotive forums

---

**Additional References:**
Google Collab from hactiv8 https://colab.research.google.com/github/FTDS-learning-materials/phase-1/blob/v2.3/w1/P1W1D1PM%20-%20Machine%20Learning%20Problem%20Framing%20-%20Training.ipynb#scrollTo=vSm5K1cawY50

![home page](image/homepage.png)
![prediction page](image/prediction_page.png)

## Contact

For questions or collaboration, please contact Hafiz Alfariz via [LinkedIn](https://www.linkedin.com/in/hafizalfariz/) or GitHub.
