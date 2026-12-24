import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused:  PReLU(x, weight)   followed by   L2-normalize along dim=1 (channels)
#
#   y[b,c,h,w] = prelu(x[b,c,h,w], weight[c])
#   out[b,c,h,w] = y[b,c,h,w] / ( sqrt(C) * ||y_bhw||_2 )
#
# The per-(b,h,w) norm ||y_bhw||_2 = sqrt(sum_c y[b,c,h,w]^2) is invariant to
# the sqrt(C) factor, so it is computed once per (b,h,w) and the full constant
# 1/(sqrt(C)*norm) is applied at store time.  weight[c] is a small per-channel
# vector, so it is loaded directly (no pre-materialised broadcast tensor needed).
# ---------------------------------------------------------------------------


@triton.jit
def _fused_prelu_norm_kernel(
    X, W, Out,
    B, C, H, Wd,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    offs_c = tl.arange(0, BLOCK_SIZE)
    c_mask = offs_c < C

    x_base = X + ((b * C) + h * Wd + w)
    w_ptr = W + offs_c

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in tl.range(0, H):
        col_ptr = x_base + i * (C * Wd)
        x = tl.load(col_ptr, mask=c_mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr, mask=c_mask, other=0.0).to(tl.float32)
        pos = tl.maximum(x, 0.0)
        neg = tl.maximum(-x, 0.0)
        y = pos + (wv * neg)
        tl.store(Out + col_ptr, y)
        acc += tl.sum(y * y)

    norm = tl.sqrt(acc)
    denom = tl.sqrt(C.to(tl.float32)) * norm
    out_base = Out + ((b * C) + h * Wd + w)
    for i in tl.range(0, H):
        col_ptr = out_base + i * (C * Wd)
        y = tl.load(col_ptr, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(col_ptr, y / denom, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        weight = self.prelu.weight  # shape (num_parameters,)
        B, C, H, Wd = x.shape
        out = torch.empty_like(x)
        if out.is_cuda or (getattr(out, "device", None) is not None and out.device.type == "npu"):
            dev = out.device
        else:
            dev = torch.device("cpu")

        BLOCK_SIZE = max(triton.next_power_of_2(max(C, 1)), 16)
        grid = (B, H, Wd)
        _fused_prelu_norm_kernel[grid](
            x, weight, out,
            B, C, H, Wd,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
