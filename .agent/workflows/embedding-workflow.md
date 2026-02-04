---
description: How to use Adult_Embedding and House_Advance_Embedding for T-JEPA
---

# Embedding Dataset Workflow for T-JEPA

## 1. Setup และ Import

```python
from scr.datasets.Adult_Embedding import Adult_Embedding
from scr.datasets.House_Advance_Embedding import House_Advance_Embedding
```

## 2. สร้าง Dataset Instance

```python
# กำหนด arguments (ต้องมี data_path)
args = {'data_path': 'scr/datasets/data'}

# สำหรับ Adult Dataset
adult_ds = Adult_Embedding(args, embedding_dim=16)

# สำหรับ House Advance Dataset
house_ds = House_Advance_Embedding(args, embedding_dim=16, use_periodic=False)
```

## 3. Load Data

```python
adult_ds.load()
house_ds.load()
```

## 4. ดู Dataset Info

```python
print(adult_ds)  # แสดง N samples, D features
print(f"Embedding dim: {adult_ds.get_embedding_dim()}")
print(f"Num tokens: {adult_ds.get_num_tokens()}")
```

## 5. แปลงเป็น Tensors

```python
import torch

# Adult (Classification)
X, y = adult_ds.to_tensor(device='cuda')

# House (Regression) - มี log target option
X, y = house_ds.to_tensor(device='cuda')
X, y_log = house_ds.to_tensor_log_target(device='cuda')
```

## 6. สร้าง Embeddings สำหรับ T-JEPA

```python
# Stacked embeddings (batch, num_tokens, embedding_dim)
embeddings = house_ds.get_stacked_embeddings(X)

# หรือแยกแต่ละ feature
feature_embs = house_ds.get_feature_embeddings(X)
```

## 7. ใช้กับ T-JEPA Model

```python
# Get embedding modules สำหรับ integrate กับ model
cat_emb, num_emb = house_ds.get_embedding_modules()

# Get feature info สำหรับ config
info = house_ds.get_feature_info()
```
