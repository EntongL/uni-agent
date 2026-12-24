import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_round_elem_kernel(x_ptr, w_ptr, b_ptr, y_ptr, B, I, O,
                           BM: tl.constexpr):
    pid_b = tl.program_id(0)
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
    rounded = tl.floor(acc + 0.5)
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
        BM = triton.next_power_of_2(B)
        if BM < 1:
            BM = 1
        _lin_round_elem_kernel[(triton.cdiv(B, BM), 1)](
            x, W, bias, y, B, I, O, BM=BM)
        return y
