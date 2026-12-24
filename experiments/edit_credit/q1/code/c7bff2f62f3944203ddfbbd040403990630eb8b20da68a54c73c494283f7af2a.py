import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_half_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    sig = tl.sigmoid(x)
    result = sig >= 0.5
    tl.store(Y + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        y = torch.empty(x_flat.shape, device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_ge_half_kernel[grid](x_flat, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return y.reshape(orig_shape)
