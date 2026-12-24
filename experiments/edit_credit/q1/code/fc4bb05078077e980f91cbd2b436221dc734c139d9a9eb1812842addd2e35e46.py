import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, batch: tl.constexpr):
    # x shape: (batch, N) ; GLU(dim=1) splits last dim in half
    # out = x[:, :N/2] * sigmoid(x[:, N/2:])
    half = N // 2
    b = tl.program_id(0)
    cols = tl.arange(0, half)
    a = tl.load(x_ptr + b * N + cols)
    bval = tl.load(x_ptr + b * N + half + cols)
    result = a * tl.sigmoid(bval)
    tl.store(out_ptr + b * half + cols, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch, N // 2), dtype=x.dtype, device=x.device)
        _glu_kernel[(batch,)](x, out, N, batch=batch)
        return out
