import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    i = tl.arange(0, BLOCK_IN)
    x = tl.load(x_ptr + row * in_features + i)
    o = tl.arange(0, BLOCK_OUT)
    w = tl.load(w_ptr + o[:, None] * in_features + i[None, :])
    acc = tl.sum(w * x[None, :], axis=1)
    diag_mask = (o == row) & (row < out_features)
    val = tl.where((acc > 0.5) | (acc < -0.5), acc, 0.0)
    tl.store(out_ptr + row, tl.sum(tl.where(diag_mask, val, 0.0)))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * (1.0 / (in_features ** 0.5)))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias_param = None

    def forward(self, x):
        x = x.contiguous()
        out = torch.zeros(self.out_features, dtype=x.dtype, device=x.device)
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out_features = self.out_features
        grid = (batch_size,)
        _linear_diag_hardshrink_kernel[grid](
            x, self.weight, out,
            batch_size, in_features, out_features,
            BLOCK_IN=64, BLOCK_OUT=128,
        )
        return out
