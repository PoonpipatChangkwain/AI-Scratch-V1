from scr.datasets.base import BaseDataset
from scr.datasets.Adult import Adult, CAT_NAME, NUM_NAME
from scr.unitls.model_utils import TASK_TYPE
import pandas as pd
import numpy
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import List,Tuple,Dict,Optional
import torch
import torch.nn as nn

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
    
    def get(self):
        return self.embeddings

cardinalities = [
            (1, 9),
            (3, 16),
            (5, 7),
            (6, 15),
            (7, 6),
            (8, 5),
            (9, 2),
            (13, 42),
        ]
cat = CategoricalEmbedding(cardinalities=cardinalities)
print(cat.embeddings)