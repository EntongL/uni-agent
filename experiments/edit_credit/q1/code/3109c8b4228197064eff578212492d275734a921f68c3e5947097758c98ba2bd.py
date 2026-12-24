import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(x_ptr, out_ptr,
                         B, C, T, OUT_T, K,
                         stride_xb, stride_ob,
                         LAMBDA, inv_K,
                         TP: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    row_in = x_ptr + b * stride_xb + c
    row_out = out_ptr + b * stride_ob + c

    # Gated raw input on 0..T-1, then prefix-sum P[0..T-1].
    # P[j] = sum_{i=0..j} g[i]; natural o-1 borrow gives P[o-1] directly.
    i = tl.arange(0, TP)
    raw = tl.load(row_in + i)
    g = tl.where(tl.abs(raw) >= LAMBDA, raw, 0.0)
    P = tl.cumsum(g, 0)

    # out[o] = (P[o+K-1] - P[o-1]) / K for o in 0..OUT_T-1
    o = tl.arange(0, TP)
    P_hi = tl.load(row_in + o + K - 1)          # == P[o+K-1], in-bounds o in 0..OUT_T-1
    P_lo = tl.load(row_in + o - 1)              # == P[o-1], in-bounds, natural borrow
    out = (P_hi - P_lo) * inv_K
    tl.store(row_out + o, out)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        K = self.kernel_size
        S = self.stride
        OUT_T = (T - K) // S + 1
        out = torch.empty((B, C, OUT_T), dtype=x.dtype, device=x.device)
        if B * C == 0 or OUT_T <= 0:
            return out

        TP = triton.next_power_of_2(T)
        stride_xb = C * T
        stride_ob = C * OUT_T
        inv_K = 1.0 / float(K)

        _hs_avgpool1d_kernel[(B * C,)](
            x, out, B, C, T, OUT_T, K,
            stride_xb, stride_ob,
            self.lambd, inv_K,
            TP,
        )
        return out
