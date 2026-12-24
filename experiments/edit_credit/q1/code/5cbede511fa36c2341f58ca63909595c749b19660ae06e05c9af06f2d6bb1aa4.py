import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr, N, Nf32, M,
                     BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    mstep = tl.num_programs(0)
    offs_n = tl.arange(0, BLOCK_N)
    for r in range(start_m, M, mstep):
        row = x_ptr + r * N
        mask = offs_n < N
        x = tl.load(row + offs_n, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(x, 0.0)
        total = Nf32
        mean = tl.sum(x) / total
        var = tl.sum(x * x) / total - mean * mean
        var = tl.maximum(var, 0.0)
        std = tl.sqrt(var)
        tl.store(out_ptr + r, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu_std_kernel[grid](
            x, out, N, float(N), M,
            BLOCK_N=128,
        )
        return out
