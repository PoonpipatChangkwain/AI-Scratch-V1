"""
House Advance Dataset Embedding Module for T-JEPA

This module provides embedding conversion for the Ames Housing dataset,
transforming categorical and numerical features into dense embeddings
suitable for T-JEPA (Tabular Joint-Embedding Predictive Architecture).
"""

from scr.datasets.base import BaseDataset
from scr.datasets.House_Advance import House_Advance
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


class PeriodicEmbedding(nn.Module):
    """
    Periodic embedding for numerical features.
    Useful for capturing periodic patterns in numerical data.
    """
    
    def __init__(self, num_features: int, embedding_dim: int = 8, sigma: float = 1.0):
        """
        Args:
            num_features: Number of numerical features
            embedding_dim: Dimension of each numerical embedding (must be even)
            sigma: Scale parameter for the periodic functions
        """
        super().__init__()
        assert embedding_dim % 2 == 0, "embedding_dim must be even for periodic embedding"
        
        self.embedding_dim = embedding_dim
        self.num_features = num_features
        self.sigma = sigma
        
        # Learnable frequencies
        if num_features > 0:
            self.frequencies = nn.ParameterList([
                nn.Parameter(torch.randn(embedding_dim // 2) * sigma)
                for _ in range(num_features)
            ])
    
    def forward(self, x: torch.Tensor, num_indices: List[int]) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, num_features)
            num_indices: List of numerical feature indices
        
        Returns:
            Periodic embeddings of shape (batch_size, num_num * embedding_dim)
        """
        if not num_indices:
            return torch.empty(x.size(0), 0)
        
        embeddings = []
        for i, idx in enumerate(num_indices):
            num_values = x[:, idx:idx+1].float()  # (batch, 1)
            freq = self.frequencies[i]  # (embedding_dim // 2,)
            
            # Compute sin and cos components
            scaled = num_values * freq  # (batch, embedding_dim // 2)
            sin_emb = torch.sin(2 * np.pi * scaled)
            cos_emb = torch.cos(2 * np.pi * scaled)
            
            emb = torch.cat([sin_emb, cos_emb], dim=-1)  # (batch, embedding_dim)
            embeddings.append(emb)
        
        return torch.cat(embeddings, dim=-1)


class House_Advance_Embedding(House_Advance):
    """
    Ames Housing Dataset with Embedding support for T-JEPA.
    
    Extends the House_Advance dataset class to provide:
    - Categorical embeddings using learned embedding tables
    - Numerical embeddings using linear projections or periodic embeddings
    - Combined feature embeddings for T-JEPA architecture
    
    Attributes:
        embedding_dim: Dimension of embeddings for each feature
        cat_embedding: CategoricalEmbedding module
        num_embedding: NumericalEmbedding or PeriodicEmbedding module
        use_periodic: Whether to use periodic embeddings for numerical features
    """
    
    def __init__(
        self, 
        args, 
        embedding_dim: int = 8,
        use_periodic: bool = False
    ):
        """
        Args:
            args: Dataset arguments (data_path, etc.)
            embedding_dim: Dimension of embeddings for each feature
            use_periodic: Whether to use periodic embeddings for numerical features
        """
        super(House_Advance_Embedding, self).__init__(args)
        self.embedding_dim = embedding_dim
        self.use_periodic = use_periodic
        self.name = 'house_advance_embedding'
        
        # Embedding modules (initialized after load)
        self.cat_embedding = None
        self.num_embedding = None
        self.scaler = StandardScaler()
    
    def load(self) -> None:
        """Load the House Advance dataset and prepare for embedding."""
        # Build path
        path = self.data_path
        if hasattr(self, 'tmp_file_names') and isinstance(self.tmp_file_names, list):
            path = os.path.join(self.data_path, self.tmp_file_names[0]) \
                   if os.path.isdir(self.data_path) else self.tmp_file_names[0]
        
        data = pd.read_csv(path)
        self.raw_df = data.copy()
        
        # Use parent's clean_data method
        data = self.clean_data(data)
        
        # Target (SalePrice for regression)
        self.y = data['SalePrice'].to_numpy().astype(np.float32)
        
        # Normalize target for regression (log transform is common for house prices)
        self.y_log = np.log1p(self.y)
        
        # Features
        X_df = data.drop(columns=['Id', 'SalePrice'], errors='ignore')
        self.X_df = X_df
        self.feature_names = X_df.columns.tolist()
        self.X = X_df.to_numpy()
        
        self.N, self.D = self.X.shape
        
        # Categorical / numerical feature indices (from parent's clean_data)
        cat_cols = [c for c in X_df.columns if c in self._encoders]
        self.cat_features = [int(X_df.columns.get_loc(c)) for c in cat_cols]
        self.num_features = [i for i in range(self.D) if i not in self.cat_features]
        
        # Cardinalities for categorical features
        self.cardinalities = [
            (idx, int(X_df.iloc[:, idx].nunique())) 
            for idx in self.cat_features
        ]
        
        # Normalize numerical features
        if self.num_features:
            num_data = self.X[:, self.num_features].astype(float)
            self.X[:, self.num_features] = self.scaler.fit_transform(num_data)
        
        self.num_or_cat = {idx: (idx in self.num_features) for idx in range(self.D)}
        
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
        
        if self.use_periodic:
            self.num_embedding = PeriodicEmbedding(
                num_features=len(self.num_features),
                embedding_dim=self.embedding_dim
            )
        else:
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
        if self.use_periodic:
            for i, idx in enumerate(self.num_features):
                num_values = x[:, idx:idx+1].float()
                freq = self.num_embedding.frequencies[i]
                scaled = num_values * freq
                sin_emb = torch.sin(2 * np.pi * scaled)
                cos_emb = torch.cos(2 * np.pi * scaled)
                emb = torch.cat([sin_emb, cos_emb], dim=-1)
                embeddings.append(emb)
        else:
            for i, idx in enumerate(self.num_features):
                num_values = x[:, idx:idx+1].float()
                emb = self.num_embedding.projections[i](num_values)
                embeddings.append(emb)
        
        return embeddings
    
    def get_stacked_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get stacked embeddings for T-JEPA (each feature as a token).
        
        Args:
            x: Input tensor of shape (batch_size, num_features)
        
        Returns:
            Stacked embeddings of shape (batch_size, num_tokens, embedding_dim)
        """
        embeddings = self.get_feature_embeddings(x)
        return torch.stack(embeddings, dim=1)
    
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
        y_tensor = torch.tensor(self.y, dtype=torch.float32, device=device)
        return X_tensor, y_tensor
    
    def to_tensor_log_target(self, device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert dataset to PyTorch tensors with log-transformed target.
        
        Args:
            device: Target device ('cpu' or 'cuda')
        
        Returns:
            Tuple of (X_tensor, y_log_tensor)
        """
        X_tensor = torch.tensor(self.X, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(self.y_log, dtype=torch.float32, device=device)
        return X_tensor, y_tensor
    
    def get_embedding_modules(self) -> Tuple[nn.Module, nn.Module]:
        """Get embedding modules for T-JEPA model."""
        return self.cat_embedding, self.num_embedding
    
    def get_feature_info(self) -> Dict:
        """
        Get feature information for T-JEPA configuration.
        
        Returns:
            Dictionary with feature metadata
        """
        return {
            'num_tokens': self.D,
            'embedding_dim': self.embedding_dim,
            'num_cat_features': len(self.cat_features),
            'num_num_features': len(self.num_features),
            'cat_indices': self.cat_features,
            'num_indices': self.num_features,
            'cardinalities': self.cardinalities,
            'feature_names': self.feature_names,
            'task_type': str(self.task_type)
        }
