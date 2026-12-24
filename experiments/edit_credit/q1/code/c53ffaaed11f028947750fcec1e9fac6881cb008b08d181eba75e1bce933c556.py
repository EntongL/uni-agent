import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_last_kernel(x_ptr, out_ptr,
                         K,
                         BLOCK_K: tl.constexpr):
    # Each program handles one (row, j) output element: reduce over the last
    # axis (length K).  Computes any_k(erf(x[row, j, k]) != 0).
    pid = tl.program_id(0)
    base = x_ptr + pid * K
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(base + offs_k, mask=mask)
    v = tl.erf(x)
    nz = tl.where((v != 0.0) & mask, 1, 0)
    res = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(out_ptr + pid, (res > 0).to(tl.uint8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match reference semantics: any along the last axis -> shape x.shape[:-1].
        x2 = x.reshape(-1, x.shape[-1])
        M, K = x2.shape
        out = torch.empty((M,), dtype=torch.uint8, device=x.device)
        BLOCK_K = max(16, triton.next_power_of_2(K))
        _erf_any_last_kernel[(M,)](x2, out, K, BLOCK_K=BLOCK_K)
        return out.reshape(x.shape[:-1])
