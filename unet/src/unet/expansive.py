import torch
import torch.nn as nn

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
        self.conv = nn.Sequential(
            nn.Conv2d(
                n_filters*2,
                n_filters,
                kernel_size,
                padding="same",
            ),
            nn.ReLU(),
            nn.Conv2d(
                n_filters,
                n_filters,
                kernel_size,
                padding="same",
            ),
            nn.ReLU(),
        )
    
    def forward(self,expansive_input,contractive_input) -> torch.Tensor:
        x = self.TransposeConv(expansive_input)
        x = torch.cat((x, contractive_input), dim=1)
        x = self.conv(x)
        return x