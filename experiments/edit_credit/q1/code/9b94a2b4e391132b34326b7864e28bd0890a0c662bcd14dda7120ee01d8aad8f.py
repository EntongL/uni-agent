import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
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


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = x.size(0)
        N = x.numel() // M
        x2 = x.view(M, N)
        out2 = torch.empty_like(x2)

        BLOCK_N = 64
        grid_n = triton.cdiv(N, BLOCK_N)
        BLOCK_M = triton.next_power_of_2(M)
        _cos_cumsum_kernel[(grid_n,)](x2, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out2.view(shape)
