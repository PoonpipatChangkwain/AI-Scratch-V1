import torch.nn as nn
import torch
from typing import List,Tuple
from scr.datasets.base import BaseDataset
from scr.datasets.Adult import Adult, CAT_NAMES, NUM_NAME
from scr.utils.model_utils import TASK_TYPE
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
class CategoricalEmbedding(nn.Module):
    '''Embedding Layers'''

    def __init__(self, cardinalities: List[Tuple[int,int]],embedding_dim:int=8):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embeddings = nn.ModuleDict()

        for idx, num_categories in cardinalities:
            self.embeddings[str(idx)] = nn.Embedding(
                num_embeddings=num_categories + 1,
                embedding_dim=embedding_dim
            )
    def forward(self, x: torch.Tensor, cat_indices: List[int]) -> torch.Tensor:
        embeddings = []
        for idx in cat_indices:
            cat_values = x[:, idx].long()
            emb = self.embeddings[str(idx)](cat_values)
            embeddings.append(emb)
        
        if not embeddings:
            return torch.empty(x.size(0), 0)
        return torch.cat(embeddings, dim=-1)

class NumericalEmbedding(nn.Module):
    def __init__(self, num_features: int, embedding_dim: int = 8):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_features = num_features

        if num_features > 0:
            self.projections = nn.ModuleList([
                nn.Linear(1, embedding_dim) for _ in range(num_features)
            ])

    def forward(self, x:torch.Tensor,num_indices:List[int]) -> torch.Tensor:
        if not num_indices:
            return torch.empty(x.size(0),0)
        embeddings = []
        for i, idx in enumerate(num_indices):
            num_values = x[:,idx:idx+1].float()
            emb = self.projections[i](num_values)
            embeddings.append(emb)
        return torch.cat(embeddings,dim=-1)


# ===== TEST CODE =====
if __name__ == '__main__':
    from scr.datasets.Adult import Adult
    
    # Load Adult dataset
    class Args:
        data_path = 'scr/datasets/data'
    
    args = Args()
    adult = Adult(args)
    adult.load()
    x_np = adult.X
    
    X = torch.tensor(x_np, dtype=torch.float32)
    print('Input shape:', X.shape)
    print('Categorical features indices:', adult.cat_features)
    print('Numerical features indices:', adult.num_features)
    print('Cardinalities:', adult.cardinalities)

    cat_emb = CategoricalEmbedding(cardinalities=adult.cardinalities,embedding_dim=12)
    cat_output = cat_emb(X, adult.cat_features)
    print("\nCategorical Embedding output shape:", cat_output.shape)
    print(cat_output)