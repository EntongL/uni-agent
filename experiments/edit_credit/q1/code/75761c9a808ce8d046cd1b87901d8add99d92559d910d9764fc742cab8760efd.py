import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tril_kernel(X, OUT, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)
    isneginf = (x == float("-inf")).to(tl.float32)
    tril_mask = (offs_m[:, None] >= offs_n[None, :]).to(tl.float32)
    res = isneginf * tril_mask
    optr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, res.to(OUT.dtype.element_ty), mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.empty(shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1] if x.dim() > 1 else x.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _isneginf_tril_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
