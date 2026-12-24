import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    C, B, H, W,
    out_total_c, out_c_offset,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (C,)  each program normalizes one channel across the whole batch.
    # x layout NCHW: element (b, c, h) at b*C*HW + c*HW + h.
    # out layout NCHW with out_total_c channels: element (b, out_c_offset+c, h)
    #   at b*out_total_c*HW + (out_c_offset+c)*HW + h.
    c = tl.program_id(0)

    HW = H * W
    N = B * HW

    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for b in range(0, B):
        base = b * C * HW + c * HW
        for off in range(0, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v
    mean = tl.sum(total) / N
    var = tl.sum(total_sq) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    bcast = tl.load(bias_ptr + c).to(tl.float32)

    for b in range(0, B):
        in_base = b * C * HW + c * HW
        out_base = b * out_total_c * HW + (out_c_offset + c) * HW
        for off in range(0, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            v = tl.load(x_ptr + in_base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + bcast
            tl.store(out_ptr + out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = self.num_features2
        total_c = C1 + C2
        out = torch.empty((B, total_c, H, W), device=x1.device, dtype=x1.dtype)

        eps = 1e-5
        BLOCK_HW = 1024

        _bn2d_train_kernel[(C1,)](
            x1, self.bn1.weight, self.bn1.bias,
            out,
            C1, B, H, W,
            total_c, 0,
            eps,
            BLOCK_HW=BLOCK_HW,
        )
        _bn2d_train_kernel[(C2,)](
            x2, self.bn2.weight, self.bn2.bias,
            out,
            C2, B, H, W,
            total_c, C1,
            eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
