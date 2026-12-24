import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_k1_kernel(x_ptr, out_ptr,
                       M, K,
                       BLOCK_K: tl.constexpr):
    # x: [M, K] (K contiguous last axis). out[m, j] = any over k of erf(x[m,j,k]) != 0.
    m = tl.program_id(0)
    j = tl.program_id(1)
    base = x_ptr + m * K + j
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(base + offs_k, mask=mask)
    v = tl.erf(x)
    nz = tl.where((v != 0.0) & mask, 1, 0)
    res = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(out_ptr + m * K + j, (res > 0).to(tl.uint8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reduce over the second-to-last axis (source reference: dim=1).
        # For 2D this equals reducing over the last axis.
        if x.dim() >= 2:
            shape = list(x.shape)
            K = shape[-2]
            lead = x.numel() // (shape[-2] * shape[-1])
            x2 = x.reshape(lead, K, shape[-1])
            M, N = lead, shape[-1]
        else:
            M, K = 1, x.shape[0]
            N = 1
            x2 = x.reshape(1, x.shape[0], 1)
        out = torch.empty((M, N), dtype=torch.uint8, device=x.device)
        BLOCK_K = max(16, triton.next_power_of_2(K))
        _erf_any_k1_kernel[(M, N)](x2, out, M, K, BLOCK_K=BLOCK_K)
        # reshape to x.shape[:-1] == (lead, N)
        return out.reshape(x.shape[:-1])
