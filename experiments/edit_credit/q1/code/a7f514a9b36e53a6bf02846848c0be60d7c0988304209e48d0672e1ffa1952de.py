import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, OUT, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # ReLU
    m = tl.sum(x, 0) / n_cols
    var = tl.sum((x - m) * (x - m), 0) / n_cols
    std = tl.sqrt(var)
    out = OUT + row
    tl.store(out, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_cols = in_features
        # next power of two >= in_features, capped below the 65535 program limit
        self.block_size = max(16, triton.next_power_of_2(in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _relu_std_kernel[(M,)](x, out, self.n_cols, BLOCK_SIZE=self.block_size)
        return out
