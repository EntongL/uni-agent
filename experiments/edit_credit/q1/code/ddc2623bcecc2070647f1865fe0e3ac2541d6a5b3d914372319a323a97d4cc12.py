import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_min_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    # Applies ReLU then min with 0.5, in-place
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)
    vals = tl.minimum(vals, 0.5)
    tl.store(x_ptr + offs, vals, mask=mask)


@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    # Applies ReLU in-place
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)
    tl.store(x_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.padding = padding
        self.kernel_size = kernel_size
        self.stride = stride
        self.n_layers = layer_config[0]
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
            for _ in range(layer_config[0])
        ])

    def forward(self, x):
        x = x.contiguous()
        B, C_in, H, W = x.shape
        oc = self.conv0.out_channels
        n = self.n_layers

        # Layer 0: conv + relu
        cur = F.conv2d(x, self.conv0.weight, self.conv0.bias, stride=self.stride, padding=self.padding)
        total = cur.numel()
        _relu_kernel[(triton.cdiv(total, 4096),)](cur, total, BLOCK=4096)

        # Intermediate layers: conv + relu
        for i in range(n):
            cur = F.conv2d(cur, self.convs[i].weight, self.convs[i].bias, stride=1, padding=self.padding)
            total = cur.numel()
            if i < n - 1:
                _relu_kernel[(triton.cdiv(total, 4096),)](cur, total, BLOCK=4096)
            else:
                # Last layer: relu + min(., 0.5)
                _relu_min_kernel[(triton.cdiv(total, 4096),)](cur, total, BLOCK=4096)

        return cur
