import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish(x):
    # relu6(x + 3) / 6 * x
    r6 = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    return r6 * x / 6.0


@triton.jit
def _topk_gather_hardswish_kernel(X, OUT,
                                  M, S,
                                  K: tl.constexpr,
                                  BM: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid % M
    pid2 = pid // M
    rs = pid2 % S
    rb = pid2 // S

    # x layout: (B, C, H, W); stride along c = S, along row = C*S
    x_ptr = X + rb * (M * S) + rs
    # out layout: (K, B, H, W); stride along k = B*S, along row = S
    out_ptr = OUT + rb * S + rs

    offs_m = tl.arange(0, BM)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m * S, mask=mask_m, other=float('-inf'))

    for kk in tl.static_range(K):
        val = tl.max(x, 0)
        hs = _hardswish(val)
        tl.store(out_ptr + kk * (M * S), hs)
        # remove this max by zeroing its first occurrence
        first = tl.argmax(x, 0, tie_break_left=True)
        x = tl.where(offs_m == first, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        S = H * W
        K = self.topk_k
        out = torch.empty((K, B, H, W), device=x.device, dtype=x.dtype)

        BM = 1
        while BM < C:
            BM *= 2
        grid = (B * S,)
        _topk_gather_hardswish_kernel[grid](x, out, C, S, K=K, BM=BM)
        # Reference returns nn.Hardswish()(torch.topk(x, k, dim=1) gather) which is a
        # list of k tensors, one per top-k rank, each of shape (B, H, W).
        return [out[k] for k in range(K)]
