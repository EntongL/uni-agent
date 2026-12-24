import torch


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        x = torch.triu(x, diagonal=self.diagonal)
        x = torch.roll(x, shifts=self.stride, dims=1)
        return x
