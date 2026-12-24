import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(Xp, Yp, Op, M, N,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(Xp + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(Yp + offs_n, mask=mask_n, other=0.0)

    sx = tl.sigmoid(xv)  # (BLOCK_M,)
    sy = tl.sigmoid(yv)  # (BLOCK_N,)

    # out[m, n, 0] = sx[m], out[m, n, 1] = sy[n]
    out_base = Op + offs_m[:, None] * (2 * N) + offs_n[None, :] * 2
    tl.store(out_base + 0, tl.broadcast_to(sx[:, None], (BLOCK_M, BLOCK_N)), mask=mask)
    tl.store(out_base + 1, tl.broadcast_to(sy[None, :], (BLOCK_M, BLOCK_N)), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M * N, 2), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, N,
                                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
