import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(x1, x2, out, M, N,
                       TILE_M: tl.constexpr, TILE_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * TILE_M + tl.arange(0, TILE_M)
    offs_k = tl.arange(0, TILE_K)
    mask_m = offs_m < M
    mask = mask_m[:, None]
    dot_acc = tl.zeros((TILE_M,), dtype=x1.dtype.element_ty)
    n1sq_acc = tl.zeros((TILE_M,), dtype=x1.dtype.element_ty)
    n2sq_acc = tl.zeros((TILE_M,), dtype=x1.dtype.element_ty)
    for k0 in range(0, N, TILE_K):
        kmask = (k0 + offs_k) < N
        kmask2 = mask_m[:, None] & kmask[None, :]
        p1 = x1 + offs_m[:, None] * N + (k0 + offs_k)[None, :]
        p2 = x2 + offs_m[:, None] * N + (k0 + offs_k)[None, :]
        a = tl.load(p1, mask=kmask2, other=0.0)
        b = tl.load(p2, mask=kmask2, other=0.0)
        dot_acc += tl.sum(a * b, axis=1)
        n1sq_acc += tl.sum(a * a, axis=1)
        n2sq_acc += tl.sum(b * b, axis=1)
    denom = tl.sqrt(n1sq_acc) * tl.sqrt(n2sq_acc)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot_acc / denom
    outp = out + offs_m
    tl.store(outp, sim, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = torch.flatten(x1, self.flatten_start_dim, self.flatten_end_dim)
        x2 = torch.flatten(x2, self.flatten_start_dim, self.flatten_end_dim)
        shape = x1.shape
        M = 1
        for s in shape[:-1]:
            M *= s
        N = shape[-1]
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        TILE_M = 32
        TILE_K = 1024
        if N < TILE_K:
            TILE_K = max(triton.next_power_of_2(N), 1)
        grid = ((M + TILE_M - 1) // TILE_M,)
        _cosine_sim_kernel[grid](x1, x2, out, M, N, TILE_M=TILE_M, TILE_K=TILE_K)
        return out.reshape(shape[:-1])
