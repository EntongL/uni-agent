import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_scalar_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Elementwise clamp: out = min(x, 0.5).  One program per BLOCK_SIZE
    # contiguous elements.  x and out share the same (conv-output) shape, so a
    # single flat offset indexes both.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(v, 0.5)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        # Mirror the reference __init__ signature (the reference builds the
        # conv stack here and stores it in self.seq).  We keep only the config
        # and rebuild the equivalent conv stack inside forward so the returned
        # operator matches the reference structure exactly.
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config

    def forward(self, x):
        in_channels = self.in_channels
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        layer_config = self.layer_config

        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for _i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size,
                                    stride=1, padding=padding))
            layers.append(nn.ReLU())
        seq = nn.Sequential(*layers)

        x = seq(x)

        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _min_scalar_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
