import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _lin_round_dot_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, I, O,
    BM: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr,
):
    """Exact fp32 tl.dot GEMM out[b,o]=round(sum_i x[b,i]*W[o,i]+bias[o]).
    Requires I%16==0 (W row stride); B/O may be non-multiples (masked)."""
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    b_offs = pid_b * BM + tl.arange(0, BM)
    o_offs = pid_o * BO + tl.arange(0, BO)
    k_offs = tl.arange(0, BK)

    x_mask = (b_offs[:, None] < B) & (k_offs[None, :] < I)
    w_mask = (o_offs[:, None] < O) & (k_offs[None, :] < I)

    xt = tl.load(x_ptr + b_offs[:, None] * I + k_offs[None, :], mask=x_mask, other=0.0)
    wt = tl.load(w_ptr + o_offs[:, None] * I + k_offs[None, :], mask=w_mask, other=0.0)

    acc = tl.dot(tl.trans(xt), wt, out_dtype=tl.float32)

    bv = tl.load(b_ptr + o_offs, mask=(o_offs < O), other=0.0)
    acc = acc + bv[None, :]
    rounded = tl.math.round(acc)

    omask = (b_offs[:, None] < B) & (o_offs[None, :] < O)
    tl.store(y_ptr + b_offs[:, None] * O + o_offs[None, :], rounded, mask=omask)


@triton.jit
def _lin_round_elem_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, I, O,
    BM: tl.constexpr,
):
    """Exact fp32 elementwise per-(row,o) reduction over K. No I-multiple or
    dot constraint; any O>0, any B, any I (K-loop BK=16)."""
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    b_offs = pid_b * BM + tl.arange(0, BM)
    o_offs = tl.arange(0, O)

    x_base = x_ptr + b_offs[:, None] * I
    w_base = w_ptr + o_offs[None, :] * I

    acc = tl.zeros((BM, O), dtype=tl.float32)
    for k in range(0, I):
        xk = tl.load(x_base + k, mask=(b_offs < B)[:, None], other=0.0)
        wk = tl.load(w_base + k, mask=(o_offs < O)[None, :], other=0.0)
        acc += xk * wk

    bv = tl.load(b_ptr + o_offs, mask=(o_offs < O), other=0.0)
    acc = acc + bv[None, :]
    rounded = tl.math.round(acc)

    omask = (b_offs[:, None] < B) & (o_offs[None, :] < O)
    tl.store(y_ptr + b_offs[:, None] * O + o_offs[None, :], rounded, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight
        bias = self.bias
        B, I = x.shape
        O = self.out_features
        if B == 0:
            return torch.empty((0, O), dtype=x.dtype, device=x.device)
        y = torch.empty((B, O), dtype=x.dtype, device=x.device)

        if I % 16 == 0 and O >= 16:
            BK = triton.next_power_of_2(I)
            if BK > 64:
                BK = 64
            if BK < 16:
                BK = 16
            BM = max(16, triton.next_power_of_2(B))
            if BM > B:
                BM = B
            if BM < 16:
                BM = 16
            BO = max(16, triton.next_power_of_2(O))
            if BO > O:
                BO = O
            if BO < 16:
                BO = 16
            _lin_round_dot_kernel[(triton.cdiv(B, BM), triton.cdiv(O, BO))](
                x, W, bias, y, B, I, O, BM=BM, BO=BO, BK=BK,
            )
        else:
            if O < 16:
                BO = triton.next_power_of_2(O)
            else:
                BO = O
            if BO < 1:
                BO = 1
            BM = max(1, triton.next_power_of_2(B))
            if BM > B:
                BM = B
            _lin_round_elem_kernel[(triton.cdiv(B, BM), 1)](
                x, W, bias, y, B, I, O, BM=BM,
            )
        return y
