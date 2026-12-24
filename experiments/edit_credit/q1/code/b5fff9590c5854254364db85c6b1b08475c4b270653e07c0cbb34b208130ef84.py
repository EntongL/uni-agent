import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr,
                    M, K,
                    BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    base = x_ptr + pid_m * K
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(base + offs_k, mask=mask)
    v = tl.erf(x)
    nz = (v != 0.0)
    nz = tl.where(mask, nz, 0)
    res = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(out_ptr + pid_m, (res > 0).to(tl.uint8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            M, K = x.shape
        elif x.dim() == 1:
            M, K = 1, x.shape[0]
        else:
            K = x.shape[-1]
            M = x.numel() // K
            x = x.reshape(M, K)
        out = torch.empty((M,), dtype=torch.uint8, device=x.device)
        BLOCK_K = max(16, triton.next_power_of_2(K))
        _erf_any_kernel[(M,)](x, out, M, K, BLOCK_K=BLOCK_K)
        if x.dim() == 2:
            return out
        if x.dim() == 1:
            return out[0:1]
        return out.reshape(-1, x.shape[-2])
