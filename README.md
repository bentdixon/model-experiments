# Introduction

Language can be used a biomarker for early detection of psychiatric illnesses, but methods for capturing linguistic signal are still in their infancy. `model-experiments` contains experiments for utilizing language as a biomarker, specifically predicting Clinical High Risk - Psychosis (shorthand: CHR) versus Community Control (CC) status. 

### Language models with classifier heads

Language models already have robust internal representations of language that can be utilized for downstream classification tasks. Challenges include variable length and inconsistent data, imbalanced classes, and overall lack of training and validation data. These models attempt to balance generalization with predictive power. Loosely inspired by these papers, but with significant adaptions to accomodate language data and psychosis-risk dataset:

[Human whole epigenome modelling for clinical applications with Pleiades (2025)](https://www.biorxiv.org/content/10.1101/2025.07.16.665231v1.full.pdf)

[Using Interpretability to Identify a Novel Class of Alzheimer's Biomarkers (2026)](https://www.goodfire.ai/research/interpretability-for-alzheimers-detection#)

All variants share one **frozen** Hugging Face base model as a feature extractor — only the lightweight classifier head trains. The backbone is model-agnostic and swappable per run via a `--model` CLI argument (with `--load-mode` for 8/4-bit quantization of large models), so the same pipeline works with any `AutoModel`.

#### Models
`classifier_mean_pool.py`: Utilizes mean pooling strategy for all participant utterance embeddings for final classification

`classifier_attention_pool.py`: Embeds each utterance separately and uses a single learned attention query to take a weighted average over a patient's utterances before final classification

`classifier_attention_pool_multihead.py`: Extends attention pooling with several independent attention queries whose pooled vectors are concatenated, letting different heads attend to different linguistic signals

`classifier_attention_pool_ffn.py`: Attention pooling with a small feed-forward layer (Linear → GELU → Dropout → Linear) before the final logit, adding nonlinear mixing of the pooled representation

`classifier_attention_pool_multihead_ffn.py`: Multi-head attention pooling with the same small feed-forward layer before the final logit

Notes for later: try a simple fine-tuned network instead

Could also finetune additional encoder-decoder layers with MLM, segment prediction / ordering tasks, etc. 

Finetune with contrastive learning?