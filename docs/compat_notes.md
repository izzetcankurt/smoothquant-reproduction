# Uyumluluk notları (yazar kodu c61476d vs. 2026 Colab ortamı)

Ortam: Colab Pro, NVIDIA L4 (23 GB, sm_89), Python 3.13, torch 2.14.1+cu130, transformers 5.24.1, datasets 5.0.1.
Yazarların hedefi: Python 3.8, torch 1.12.1+cu113, transformers 4.36.

| Sorun | Sebep | Çözüm |
|---|---|---|
| `load_dataset("wikitext", ...)` → HfUriError | HF Hub artık `namespace/name` zorunlu | `Salesforce/wikitext` (ppl_eval.py:66 yamalanmalı) |
| `smoothquant-scales/opt-125m.pt` 404 | HF'de yalnızca opt-1.3b ve üstü var | Ölçekleri `get_act_scales` ile kendimiz üretiyoruz |
| `pip install -e .` sonrası import hatası | Çalışan kernel yeni path'i görmüyor | `sys.path.insert(0, '/content/smoothquant')` |
| Colab Secrets okunamıyor | VS Code kernel'i Colab UI değil | `notebook_login()` |
| torch-int (gerçek INT8) | CUDA 11.3 / torch 1.12'ye bağlı | `torch._int_mm` (L4'te doğru çalıştığı test edildi) |

## Smoke test — OPT-125M, WikiText-2 test, 40×512 token (2026-12-19)
Kalibrasyon: Pile val'den 128 örnek; α = 0.5; W8A8 = per-channel ağırlık + per-token dinamik aktivasyon (`quantize_model` varsayılanı)

| Yöntem | PPL |
|---|---|
| FP16 | 41.44 |
| W8A8 naive | 41.76 |
| SmoothQuant W8A8 | 41.59 |

Yorum: 125M'de sistematik outlier yok, bu yüzden naive de neredeyse kayıpsız. Bu makaleyle tutarlı (outlier'lar ~6.7B'de ortaya çıkıyor).
