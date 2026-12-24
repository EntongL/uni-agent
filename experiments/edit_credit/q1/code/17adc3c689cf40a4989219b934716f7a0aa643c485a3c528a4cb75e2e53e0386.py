import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Y,
                     n_rows, n_cols,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols

    mean = 0.0
    m2 = 0.0
    cnt = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        mean += tl.sum(r)
        m2 += tl.sum(r * r)
        cnt += tl.sum(mask.to(tl.float32))

    mean = mean / cnt
    var = m2 / cnt - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)

    tl.store(Y + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows, n_cols = x.shape
        y = torch.empty(n_rows, 1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _relu_std_kernel[(n_rows,)](
            x, y,
            n_rows, n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
