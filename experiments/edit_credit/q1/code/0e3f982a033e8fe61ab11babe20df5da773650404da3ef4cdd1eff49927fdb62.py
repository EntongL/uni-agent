import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_log_kernel(x_ptr, out_ptr, N, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    m = -float('inf')
    # online max pass
    for start in tl.range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(base + offs, mask=mask)
        blk_max = tl.max(x)
        m = tl.maximum(m, blk_max)
    # sum exp pass
    l = 0.0
    for start in tl.range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(base + offs, mask=mask)
        l += tl.sum(tl.exp(x - m))
    lse = m + tl.log(l)
    result = tl.log(lse)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, K = x.shape
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        _logsumexp_log_kernel[(N,)](x, out, N, K, BLOCK_K=128)
        return out
