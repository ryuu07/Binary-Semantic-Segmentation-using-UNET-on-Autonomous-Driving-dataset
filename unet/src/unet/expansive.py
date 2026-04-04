import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ExpansiveBlock"]

class ExpansiveBlock(nn.Module):
    def __init__(self,in_channels,kernel_size,strides,n_filters=32):
        super().__init__()
        self.TransposeConv = nn.ConvTranspose2d(
            in_channels,
            n_filters,
            kernel_size,
            stride=strides,
            padding=0, #TODO: need to change the logic and add a custom padding function to make the output size same as the skip connection
        )
        self.conv1 = nn.Conv2d(
            in_channels=n_filters * 2, # this is multiplied by 2 because skip connection is concatenated and passed to this conv, adn number of channels is same in skip connection and output of Transpose Conv
            out_channels=n_filters,
            kernel_size=kernel_size,
            padding="same"
        )
        self.conv2 = nn.Conv2d(
            in_channels=n_filters,
            out_channels=n_filters,
            kernel_size=kernel_size,
            padding="same"
        )
    
    def forward(self,expansive_input,contractive_input) -> torch.Tensor:
        conv = self.TransposeConv(expansive_input)
        merge = torch.cat((conv,contractive_input), dim=1)
        
        conv = F.relu(self.conv1(merge))
        conv = F.relu(self.conv2(conv))
        return conv