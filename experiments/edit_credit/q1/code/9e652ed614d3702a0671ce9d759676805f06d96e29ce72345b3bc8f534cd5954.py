import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(X, OUT, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    n_mask = offs_n < N
    m_mask = offs_m < M

    col = pid * BLOCK_N + offs_n
    s1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for mb in range(0, M, BLOCK_M):
        row = mb + offs_m
        mask = n_mask[:, None] & m_mask[None, :]
        ptr = X + row[:, None] * M + col[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)
        s1 += tl.sum(x, 0)
        s2 += tl.sum(x * x, 0)

    nn_ = N.to(tl.float32)
    mean = s1 / nn_
    var = (s2 - nn_ * mean * mean) / (nn_ - 1.0)
    stdv = tl.sqrt(tl.maximum(var, 0.0))
    out = tl.sin(stdv)
    tl.store(OUT + pid * BLOCK_N + offs_n, out, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_dim = x.dim()
        orig_shape = x.shape
        if self.dim < 0:
            dim = (self.dim + orig_dim) % orig_dim
        else:
            dim = self.dim

        xp = x.contiguous()
        if dim == 0:
            A = xp
        else:
            perm = [dim] + [d for d in range(orig_dim) if d != dim]
            A = xp.permute(perm).contiguous()

        # keep reference dtype; tl.sum promotes fp16/bf16 partial sums to fp32,
        # matching torch.std fp32 accumulation; store casts back to element type.
        M = int(A.shape[0])
        N = int(A.numel() // M)

        out_flat = torch.empty((N,), device=A.device, dtype=A.dtype)

        BLOCK_N = min(128, triton.next_power_of_2(max(N, 1)))
        BLOCK_M = min(128, triton.next_power_of_2(max(M, 1)))
        grid = (triton.cdiv(N, BLOCK_N),)
        _std_sin_kernel[grid](A, out_flat, N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

        out_shape = [orig_shape[d] for d in range(orig_dim) if d != dim]
        res = out_flat.view(out_shape)
        return res.to(x.dtype)
