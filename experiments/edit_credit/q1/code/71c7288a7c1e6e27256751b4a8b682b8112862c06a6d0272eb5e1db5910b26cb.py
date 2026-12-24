import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * 64 + tl.arange(0, 64)

    x_ptrs = X_ptr + rm[:, None] * stride_xm + tl.arange(0, BK)[None, :] * stride_xk
    w_ptrs = W_ptr + rn[:, None] * stride_wn + tl.arange(0, BK)[None, :] * stride_wk

    acc = tl.zeros((BM, 64), dtype=tl.float32)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs).to(tl.float32)
        w = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(B_ptr + rn).to(tl.float32)
    acc += bias[None, :]

    # y = F.elu(acc): where(acc > 0, acc, exp(acc) - 1) == where(acc>0, acc, ln1p(exp(acc)))
    y = tl.where(acc > 0.0, acc, tl.log1p(tl.exp(acc)))

    # z = F.hardshrink(y): where(y > 1 or y < -1, y, 0)
    z = tl.where((y > 1.0) | (y < -1.0), y, 0.0)

    o_ptrs = Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(o_ptrs, z)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BK = 64
        _linear_elu_hardshrink[(M // BM, N // 64)](
            x, w, b, out,
            M,
            N, K,
            BM, BK,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
