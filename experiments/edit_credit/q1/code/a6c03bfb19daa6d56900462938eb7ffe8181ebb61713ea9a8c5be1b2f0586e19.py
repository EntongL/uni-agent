import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(X1_PTR, T1_PTR, X2_PTR, OUT_PTR,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x1_ptrs = X1_PTR + offs_m[:, None] * N + offs_n[None, :]
    t1_ptrs = T1_PTR + offs_m[:, None] * N + offs_n[None, :]
    x2_ptrs = X2_PTR + offs_m[:, None] * N + offs_n[None, :]

    x1 = tl.load(x1_ptrs)
    t1 = tl.load(t1_ptrs)
    x2 = tl.load(x2_ptrs)

    # y1 = logical_and(x1, tensor1) -> bool (non-zero check)
    y1 = (x1 != 0) & (t1 != 0)
    # y2 = floor(x2)
    y2 = tl.floor(x2)
    # result = logical_and(y1, y2) -> y1 & (y2 != 0)
    result = y1 & (y2 != 0)

    out_ptrs = OUT_PTR + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        M, N = x1.shape
        OUT = torch.empty(x1.shape, dtype=torch.bool, device=x1.device)
        BLOCK_M: tl.constexpr = 16
        BLOCK_N: tl.constexpr = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logical_and_floor_kernel[grid](x1, self.tensor1, x2, OUT, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return OUT
