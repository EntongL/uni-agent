import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(
    x1_ptr, x2_ptr, out_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    base1 = x1_ptr + pid * K
    base2 = x2_ptr + pid * K

    dot_sum = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    s1 = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    s2 = tl.zeros((), dtype=x1_ptr.dtype.element_ty)

    for start in range(0, K, BLOCK_K):
        cur = start + offs_k
        m = cur < K
        a = tl.load(base1 + cur, mask=m, other=0.0)
        b = tl.load(base2 + cur, mask=m, other=0.0)
        dot_sum += tl.sum(a * b)
        s1 += tl.sum(a * a)
        s2 += tl.sum(b * b)

    denom = tl.sqrt(s1) * tl.sqrt(s2)
    sim = dot_sum / denom
    tl.store(out_ptr + pid, sim)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        sdim = self.flatten_start_dim
        edim = self.flatten_end_dim
        nd = x1.dim()
        if edim < 0:
            edim = edim + nd
        leading = 1
        for d in range(sdim):
            leading *= x1.shape[d]
        K = 1
        for d in range(sdim, edim + 1):
            K *= x1.shape[d]
        B = leading
        x1c = x1.reshape(B, K).contiguous()
        x2c = x2.reshape(B, K).contiguous()
        out = torch.empty((B,), dtype=x1c.dtype, device=x1c.device)
        BLOCK_K = 1024
        _flatten_cosine_kernel[(B,)](
            x1c, x2c, out,
            K,
            BLOCK_K=BLOCK_K,
        )
        return out
