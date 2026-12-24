import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out,
                    N, D,
                    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    base = X + pid_m * N * D
    out_ptr = Out + pid_m * D + pid_d
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for n0 in tl.range(0, N, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        offs = n * D + pid_d
        x = tl.load(base + offs)
        e = tl.erf(x)
        acc = tl.maximum(acc, e)
    anyv = tl.max(acc)
    tl.store(out_ptr, (anyv > 0.0).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, D = x.shape
        out = torch.empty((M, D), device=x.device, dtype=torch.bool)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_N = max(1, min(BLOCK_N, 1024))
        grid = (M, D)
        _erf_any_kernel[grid](x, out, N, D,
                              BLOCK_N=BLOCK_N, BLOCK_D=1)
        return out
