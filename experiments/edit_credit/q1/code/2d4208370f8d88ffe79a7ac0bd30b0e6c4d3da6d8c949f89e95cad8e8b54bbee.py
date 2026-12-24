import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tril_2d_kernel(X, OUT, M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)

    # isneginf: element equals negative infinity (NaN excluded by isinf)
    isneginf = tl.isinf(x) & (x < 0)

    # tril: keep lower triangle including diagonal (row index >= col index)
    tril_keep = offs_m[:, None] >= offs_n[None, :]
    res = (isneginf & tril_keep).to(tl.int8)

    optr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.empty(shape))

    def forward(self, x):
        x = x.contiguous()
        assert x.dim() == 2, "reference operator is 2D isneginf+tril"
        M, N = int(x.shape[0]), int(x.shape[1])
        dev = x.device
        out_i8 = torch.empty((M, N), dtype=torch.int8, device=dev)

        BM = max(1, min(triton.next_power_of_2(M), 32))
        BN = max(1, min(triton.next_power_of_2(N), 32))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _isneginf_tril_2d_kernel[grid](x, out_i8, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return out_i8.to(torch.bool)
