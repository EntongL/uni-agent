import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in range(pid, n_elements, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.minimum(x, 0.5)
        tl.store(Y + offs, y, mask=mask)


def _clamp_forward(x, BLOCK_SIZE=1024):
    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = (256,)
    _clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

    def forward(self, x):
        x = self.seq(x)
        return _clamp_forward(x)
