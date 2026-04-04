import torch
import torch.nn as nn
import torch.nn.functional as F
from .contractive import ContractiveBlock
from .expansive import ExpansiveBlock

__all__ = ["UNet"]

class UNet(nn.Module):
    def __init__(self,n_classes, n_filters=32):
        super().__init__()
        self.n_filters = n_filters
        self.classes = n_classes