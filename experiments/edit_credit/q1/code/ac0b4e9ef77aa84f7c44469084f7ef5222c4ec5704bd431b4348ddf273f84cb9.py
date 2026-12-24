import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_or_kernel(x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                   B, I, O,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptrs = x_ptr + rm[:, None] * I + rk[None, :]
    # w is nn.Linear weight [O, I]; F.linear computes x @ w.T, so w[n, k] = n*I + k
    w_ptrs = w_ptr + rn[None, :] * I + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, I, BK):
        xv = tl.load(x_ptrs)                                  # (BM, BK) fp32
        # m = logical_or(x > 0, x < 1) as an exact 0.0/1.0 fp32 value.
        # fp32 comparisons are exact for randn values, so this reproduces the
        # reference torch.logical_or(x > 0, x < 1).float() bit-for-bit.
        m = tl.where(xv > 0.0, 1.0, 0.0)
        m = tl.where(xv < 1.0, 1.0, m)
        w = tl.load(w_ptrs)                                   # (BK, BN) fp32
        acc = tl.dot(m, w, acc)
        x_ptrs += BK
        w_ptrs += BK * I

    b = tl.load(b_ptr + rn)          # (BN,) nn.Linear bias
    sb = tl.load(bias_ptr + rn)      # (BN,) Model self.bias
    acc = acc + b[None, :] + sb[None, :]

    out_ptrs = out_ptr + rm[:, None] * O + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, I = x.shape
        w = self.linear.weight          # [O, I] fp32
        b = self.linear.bias            # [O]
        bias = self.bias                # [O]
        O = w.shape[0]

        out = torch.empty((B, O), device=x.device, dtype=torch.float32)

        BM = min(64, B)
        BN = min(64, O)
        BK = min(32, I)
        grid = (triton.cdiv(B, BM), triton.cdiv(O, BN))
        _lin_or_kernel[grid](x, w, b, bias, out, B, I, O, BM=BM, BN=BN, BK=BK)
        return out
