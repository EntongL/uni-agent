import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_std_relu_kernel(X, OUT, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = X + pid * in_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(row + offs, mask=mask, other=0.0).to(tl.float64)
    x = tl.maximum(x, 0.0)  # relu
    n = tl.cast(in_features, tl.float64)
    mean = tl.sum(x, 0) / n
    d = x - mean
    var = tl.sum(d * d, 0) / n
    # unbiased=False population std
    std = tl.sqrt(var)
    tl.store(OUT + pid, tl.cast(std, x.dtype))


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty((batch_size, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(in_features)
        _row_std_relu_kernel[(batch_size,)](x, out, in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
