import torch
import torch.nn as nn


__all__ = ["ContractiveBlock"]


class ContractiveBlock(nn.Module):
    def __init__(self, in_channels: int, n_filters: int, kernel_size: int, dropout: float = 0, max_pooling: bool = True):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                n_filters,
                kernel_size,
                padding = "same",
            ),
            nn.ReLU(),
            nn.Conv2d(
                n_filters,
                n_filters,
                kernel_size,
                padding = "same",
            ),
            nn.ReLU(),
        )
        self.Dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.MaxPooling = nn.MaxPool2d(kernel_size=2) if max_pooling else None
    
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        conv = self.conv(x)
        if self.Dropout:
            conv = self.Dropout(conv)
        if self.MaxPooling:
            next_layer = self.MaxPooling(conv)
        else:
            next_layer = conv
        
        skip_connection = conv
        return next_layer, skip_connection