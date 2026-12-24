import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    total = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    ssq = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_SIZE):
        cur = start + offs
        m = cur < N
        v = tl.load(base + cur, mask=m, other=0.0)
        v = tl.maximum(v, 0.0)
        total += v
        ssq += v * v

    mean = tl.sum(total) / N
    variance = tl.sum(ssq) / N - mean * mean
    variance = tl.maximum(variance, 0.0)
    std = tl.sqrt(variance)
    tl.store(out_ptr + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.relu = nn.ReLU()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
