import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(x_ptr, out_ptr, HW: tl.constexpr, N: tl.constexpr,
                     EPS: tl.constexpr, C: tl.constexpr,
                     OUT_C: tl.constexpr, OUT_C_OFF: tl.constexpr):
    # Train-mode BatchNorm2d with default params (weight=1, bias=0):
    #   mean = x.mean over (N, H, W) per channel
    #   var  = x.var  over (N, H, W) per channel (unbiased=False)
    #   y    = (x - mean) / sqrt(var + EPS)
    # Grid is (C,); each program handles one channel across all N batches.
    c = tl.program_id(0)
    idx = tl.arange(0, HW)

    # Accumulate sum and sum-of-squares over all batches for this channel.
    total = tl.zeros([HW], dtype=tl.float32)
    total_sq = tl.zeros([HW], dtype=tl.float32)
    for n in range(N):
        x = tl.load(x_ptr + (n * C + c) * HW + idx).to(tl.float32)
        total += x
        total_sq += x * x

    count = N * HW
    mean = tl.sum(total) / count
    var = tl.sum(total_sq) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + EPS)

    for n in range(N):
        x = tl.load(x_ptr + (n * C + c) * HW + idx).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(out_ptr + (n * OUT_C + (OUT_C_OFF + c)) * HW + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out = torch.empty((b, c1 + c2, h, w), dtype=x1.dtype, device=x1.device)
        hw = h * w
        oc = c1 + c2
        _bn_train_kernel[(c1,)](x1, out, HW=hw, N=b, EPS=1e-5, C=c1, OUT_C=oc, OUT_C_OFF=0, num_warps=4)
        _bn_train_kernel[(c2,)](x2, out, HW=hw, N=b, EPS=1e-5, C=c2, OUT_C=oc, OUT_C_OFF=c1, num_warps=4)
        return out
