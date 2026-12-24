import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out,
                    N, D,
                    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    base = X + pid_m * N * D
    out_ptr = Out + pid_m
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for n0 in tl.range(0, N, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_D)
        offs = n[:, None] * D + d[None, :]
        x = tl.load(base + offs)
        e = tl.erf(x)
        acc = tl.maximum(acc, tl.max(e, axis=0))
    anyv = tl.max(acc)
    tl.store(out_ptr, (anyv > 0.0).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, D = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 8
        grid = (M,)
        _erf_any_kernel[grid](x, out, N, D,
                              BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out
