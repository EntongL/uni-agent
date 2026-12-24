import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_small(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # one program handles all M rows for a BLOCK_N-wide column slice
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(base, mask=mask2d, other=0.0)
    c = tl.cos(x_tile)
    incl = tl.cumsum(c, axis=0)
    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base, incl, mask=mask2d)


@triton.jit
def _cos_cumsum_large(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # parallel over M blocks; each recomputes the global prefix by scanning prior blocks
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(base, mask=mask2d, other=0.0)
    c = tl.cos(x_tile)
    incl = tl.cumsum(c, axis=0)
    acc = tl.zeros((BLOCK_N,), dtype=c.dtype)
    for pm in range(pid_m):
        om = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        mm = om < M
        mb = x_ptr + om[:, None] * N + offs_n[None, :]
        xt = tl.load(mb, mask=(mm[:, None] & mask_n[None, :]), other=0.0)
        acc += tl.sum(tl.cos(xt), axis=0)
    incl = incl + acc[None, :]
    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base, incl, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 0:
            return x.new_empty(x.shape)
        M = shape[0]
        N = 1
        for d in shape[1:]:
            N *= d
        x2 = x.reshape(M, N)
        out2 = torch.empty_like(x2)

        BLOCK_N = 64
        grid_n = triton.cdiv(N, BLOCK_N)
        if M <= 1024:
            BLOCK_M = triton.next_power_of_2(max(1, M))
            _cos_cumsum_small[(grid_n,)](x2, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            BM = 1024
            _cos_cumsum_large[(triton.cdiv(M, BM), grid_n)](x2, out2, M, N, BLOCK_M=BM, BLOCK_N=BLOCK_N)

        return out2.reshape(shape)
