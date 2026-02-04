"""
Adult Dataset Embedding Module for T-JEPA

This module provides embedding conversion for the Adult dataset,
transforming categorical and numerical features into dense embeddings
suitable for T-JEPA (Tabular Joint-Embedding Predictive Architecture).
"""

from scr.datasets.base import BaseDataset
from scr.datasets.Adult import Adult, CAT_NAME, NUM_NAME
from scr.unitls.model_utils import TASK_TYPE
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn as nn


class CategoricalEmbedding(nn.Module):
    """Embedding layer for categorical features."""
    
    def __init__(self, cardinalities: List[Tuple[int, int]], embedding_dim: int = 8):
        """
        Args:
            cardinalities: List of (feature_idx, num_categories) tuples
            embedding_dim: Dimension of each categorical embedding
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embeddings = nn.ModuleDict()
        
        for idx, num_categories in cardinalities:
            self.embeddings[str(idx)] = nn.Embedding(
                num_embeddings=num_categories + 1,  # +1 for unknown/padding
                embedding_dim=embedding_dim
            )
    
    def forward(self, x: torch.Tensor, cat_indices: List[int]) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, num_features)
            cat_indices: List of categorical feature indices
        
        Returns:
            Concatenated embeddings of shape (batch_size, num_cat * embedding_dim)
        """
        embeddings = []
        for idx in cat_indices:
            cat_values = x[:, idx].long()
            emb = self.embeddings[str(idx)](cat_values)
            embeddings.append(emb)
        
        if embeddings:
            return torch.cat(embeddings, dim=-1)
        return torch.empty(x.size(0), 0)


class NumericalEmbedding(nn.Module):
    """Embedding layer for numerical features using linear projection."""
    
    def __init__(self, num_features: int, embedding_dim: int = 8):
        """
        Args:
            num_features: Number of numerical features
            embedding_dim: Dimension of each numerical embedding
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_features = num_features
        
        if num_features > 0:
            self.projections = nn.ModuleList([
                nn.Linear(1, embedding_dim) for _ in range(num_features)
            ])
    
    def forward(self, x: torch.Tensor, num_indices: List[int]) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, num_features)
            num_indices: List of numerical feature indices
        
        Returns:
            Concatenated embeddings of shape (batch_size, num_num * embedding_dim)
        """
        if not num_indices:
            return torch.empty(x.size(0), 0)
        
        embeddings = []
        for i, idx in enumerate(num_indices):
            num_values = x[:, idx:idx+1].float()
            emb = self.projections[i](num_values)
            embeddings.append(emb)
        
        return torch.cat(embeddings, dim=-1)


class Adult_Embedding(Adult):
    """
    Adult Dataset with Embedding support for T-JEPA.
    
    Extends the Adult dataset class to provide:
    - Categorical embeddings using learned embedding tables
    - Numerical embeddings using linear projections
    - Combined feature embeddings for T-JEPA architecture
    
    Attributes:
        embedding_dim: Dimension of embeddings for each feature
        cat_embedding: CategoricalEmbedding module
        num_embedding: NumericalEmbedding module
    """
    
    def __init__(self, args, embedding_dim: int = 8):
        """
        Args:
            args: Dataset arguments (data_path, etc.)
            embedding_dim: Dimension of embeddings for each feature
        """
        super(Adult_Embedding, self).__init__(args)
        self.embedding_dim = embedding_dim
        self.name = 'adult_embedding'
        
        # Embedding modules (initialized after load)
        self.cat_embedding = None
        self.num_embedding = None
        self.scaler = StandardScaler()
        
        # Label encoders for categorical features
        self._label_encoders: Dict[str, LabelEncoder] = {}
    
    def load(self) -> None:
        """Load the Adult dataset and prepare for embedding."""
        path = os.path.join(self.data_path, self.tmp_file_names[0])
        df = pd.read_csv(path)
        self.raw_df = df.copy()
        
        # Handle missing values
        df = df.replace('?', np.nan)
        df = df.dropna()
        
        # Encode target
        target_col = 'income'
        if target_col in df.columns:
            le_target = LabelEncoder()
            self.y = le_target.fit_transform(df[target_col])
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        # Identify categorical and numerical columns
        cat_cols = [c for c in CAT_NAME if c in df.columns]
        
        # All numeric columns except target
        all_num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in all_num_cols if c != target_col]
        
        # Label encode categorical features
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._label_encoders[col] = le
        
        # Build feature matrix
        feature_cols = cat_cols + num_cols
        X_df = df[feature_cols]
        self.X_df = X_df
        self.feature_names = feature_cols
        
        # Store indices
        self.cat_features = list(range(len(cat_cols)))
        self.num_features = list(range(len(cat_cols), len(feature_cols)))
        
        # Compute cardinalities for categorical features
        self.cardinalities = [
            (idx, int(X_df.iloc[:, idx].nunique())) 
            for idx in self.cat_features
        ]
        
        # Convert to numpy
        self.X = X_df.to_numpy()
        self.N, self.D = self.X.shape
        
        # Normalize numerical features
        if self.num_features:
            num_data = self.X[:, self.num_features].astype(float)
            self.X[:, self.num_features] = self.scaler.fit_transform(num_data)
        
        self.num_or_cat = {
            idx: (idx in self.num_features) for idx in range(self.D)
        }
        
        self.is_loaded = True
        self.is_data_loaded = True
        
        # Initialize embedding modules
        self._init_embeddings()
    
    def _init_embeddings(self) -> None:
        """Initialize embedding modules after data loading."""
        self.cat_embedding = CategoricalEmbedding(
            cardinalities=self.cardinalities,
            embedding_dim=self.embedding_dim
        )
        self.num_embedding = NumericalEmbedding(
            num_features=len(self.num_features),
            embedding_dim=self.embedding_dim
        )
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get combined embeddings for input features.
        
        Args:
            x: Input tensor of shape (batch_size, num_features)
        
        Returns:
            Combined embeddings of shape (batch_size, total_embedding_dim)
        """
        cat_emb = self.cat_embedding(x, self.cat_features)
        num_emb = self.num_embedding(x, self.num_features)
        
        # Concatenate categorical and numerical embeddings
        if cat_emb.size(-1) > 0 and num_emb.size(-1) > 0:
            return torch.cat([cat_emb, num_emb], dim=-1)
        elif cat_emb.size(-1) > 0:
            return cat_emb
        else:
            return num_emb
    
    def get_feature_embeddings(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Get individual embeddings for each feature (for T-JEPA masking).
        
        Args:
            x: Input tensor of shape (batch_size, num_features)
        
        Returns:
            List of embeddings, one per feature, each of shape (batch_size, embedding_dim)
        """
        embeddings = []
        
        # Categorical feature embeddings
        for idx in self.cat_features:
            cat_values = x[:, idx].long()
            emb = self.cat_embedding.embeddings[str(idx)](cat_values)
            embeddings.append(emb)
        
        # Numerical feature embeddings
        for i, idx in enumerate(self.num_features):
            num_values = x[:, idx:idx+1].float()
            emb = self.num_embedding.projections[i](num_values)
            embeddings.append(emb)
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Get total embedding dimension."""
        num_cat = len(self.cat_features)
        num_num = len(self.num_features)
        return (num_cat + num_num) * self.embedding_dim
    
    def get_num_tokens(self) -> int:
        """Get number of tokens (features) for T-JEPA."""
        return self.D
    
    def to_tensor(self, device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert dataset to PyTorch tensors.
        
        Args:
            device: Target device ('cpu' or 'cuda')
        
        Returns:
            Tuple of (X_tensor, y_tensor)
        """
        X_tensor = torch.tensor(self.X, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(self.y, dtype=torch.long, device=device)
        return X_tensor, y_tensor
    
    def get_embedding_modules(self) -> Tuple[nn.Module, nn.Module]:
        """Get embedding modules for T-JEPA model."""
        return self.cat_embedding, self.num_embedding
