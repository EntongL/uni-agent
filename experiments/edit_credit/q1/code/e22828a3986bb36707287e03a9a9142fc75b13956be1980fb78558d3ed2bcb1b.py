import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, M, W, H,
                      BM: tl.constexpr, BN: tl.constexpr):
    # x_ptr : [M, H, W] contiguous (one channel slice)
    # out_ptr : [M, W]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < W
    mask = mask_m[:, None] & mask_n[None, :]

    sum_log = tl.zeros((BM, BN), dtype=tl.float32)
    neg = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(H):
        ptr = x_ptr + offs_m[:, None] * (H * W) + h * W + offs_n[None, :]
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        t = tl.sigmoid(x)
        m = x * t
        neg += (m < 0).to(tl.float32)
        sum_log += tl.log(tl.abs(m) + 1e-30)

    prod = tl.exp(sum_log)
    prod = tl.where((neg % 2.0) > 0.5, -prod, prod)

    out_ptrs = out_ptr + offs_m[:, None] * W + offs_n[None, :]
    tl.store(out_ptrs, prod.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, C, H, W = x.shape
        out = torch.empty((M, C, 1, W), device=x.device, dtype=x.dtype)
        BM = min(64, max(1, M))
        BN = min(64, max(1, W))
        grid = (triton.cdiv(M, BM), triton.cdiv(W, BN))
        for c in range(C):
            xc = x[:, c, :, :].reshape(M, H, W)
            oc = out[:, c, 0, :].reshape(M, W)
            _mish_prod_kernel[grid](xc, oc, M, W, H, BM=BM, BN=BN)
        return out
