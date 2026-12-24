import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(X1_ptr, X2_ptr, T1_ptr, OUT_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x1 = tl.load(X1_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    t1 = tl.load(T1_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    x2 = tl.load(X2_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)

    # y1 = logical_and(x1, t1): non-zero AND non-zero
    y1 = (x1 != 0) & (t1 != 0)
    # y2 = floor(x2), then logical_and treats non-zero as True
    y2_floored = tl.floor(x2)
    y2 = (y2_floored != 0)

    result = y1 & y2

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(x1.shape, dtype=torch.bool, device=x1.device)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logical_and_floor_kernel[grid](x1, x2, self.tensor1, out, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
