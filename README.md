# Task3_AI_13524065

Dere Detector : multimodal classification (teks + citra) untuk kuis Kaggle. Pipeline final memakai transformer **XLM-RoBERTa Large** pada teks; eksperimen vision memakai **DINOv3** (`vit_base_patch16_dinov3.lvd1689m`).

## Struktur Repository

```
Task3_AI_13524065/
├── notebooks/
│   └── dere.ipynb          # notebook lengkap (EDA, training, submission)
├── docs/
│   ├── Task3_AI_13524065.pdf   # jawaban 3 kode soal
│   └── Task3_AI_13524065.tex   # sumber LaTeX
└── README.md
```

## Cara Run

1. Clone repo:

   ```
   git clone <url-repo-ini>
   cd Task3_AI_13524065
   ```
2. Buka notebook:

   ```
   jupyter notebook notebooks/dere.ipynb
   ```

   (jalankan juga di Kaggle Notebooks dengan GPU bila ingin mengulang training)

Dependensi utama: `torch`, `transformers`, `timm`, `pandas`, `numpy`, `scikit-learn`, `Pillow`.

## Model & Inference

Model akhir (XLM-RoBERTa Large) di-save dan tersedia di Google Drive:

- **Google Drive:** https://drive.google.com/drive/folders/1gTNOD9lCbjDGGLh9K4p1xwoKzWRUuMsE?hl=id

Model disimpan dalam format Hugging Face (`config.json` + `model.safetensors` + `tokenizer/`). Unduh folder tersebut lalu jalankan inference:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "path/ke/folder/model"          # folder hasil unduhan
tokenizer  = AutoTokenizer.from_pretrained(model_path, use_fast=True)
model      = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

text = "contoh teks untuk diklasifikasi"
enc  = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")

with torch.inference_mode():
    logits = model(**enc).logits
    label  = logits.argmax(dim=-1).item()

print("prediksi kelas:", label)   # petakan label ke label_encoder yang sama saat training
```

## Bonus

Video penjelasan pengerjaan:

- **YouTube:** https://youtu.be/CXaT8h772Rw
