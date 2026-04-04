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

        # Contracting path
        self.cblock1 = ContractiveBlock(3, n_filters, 3)
        self.cblock2 = ContractiveBlock(n_filters, n_filters*2, 3)
        self.cblock3 = ContractiveBlock(n_filters*2, n_filters*4, 3)
        self.cblock4 = ContractiveBlock(n_filters*4, n_filters*8, 3, dropout=0.3)
        self.cblock5 = ContractiveBlock(n_filters*8, n_filters*16, 3, dropout=0.3, max_pooling=False) #bottleneck layer in unet/ aka the last layer

        self.ublock6 = ExpansiveBlock(n_filters*16,2,2,n_filters*8)
        self.ublock7 = ExpansiveBlock(n_filters*8,2,2,n_filters*4)
        self.ublock8 = ExpansiveBlock(n_filters*4,2,2,n_filters*2)
        self.ublock9 = ExpansiveBlock(n_filters*2,2,2,n_filters)


        self.conv10 = nn.Conv2d(n_filters,n_filters, kernel_size=3, padding="same")
        self.unethead = nn.Conv2d(n_filters,n_classes, kernel_size=1, padding="same")
        
    def forward(self,x):
        c1, s1 = self.cblock1(x)
        c2, s2 = self.cblock2(c1)
        c3, s3 = self.cblock3(c2)
        c4, s4 = self.cblock4(c3)
        c5, _ = self.cblock5(c4) # last layer

        u1 = self.ublock6(c5,s4)
        u2 = self.ublock7(u1,s3)
        u3 = self.ublock8(u2,s2)
        u4 = self.ublock9(u3,s1)

        conv = self.conv10(u4)
        conv = F.relu(conv)

        conv = self.unethead(conv)

        return conv