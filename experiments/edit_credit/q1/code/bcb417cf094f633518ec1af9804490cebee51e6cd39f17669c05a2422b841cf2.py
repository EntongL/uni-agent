import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    out_ptr,
    C1, C2, B, H, W,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (C1 + C2,)  program c handles channel c.
    # c in [0, C1) -> x1 channel c ; c in [C1, C1+C2) -> x2 channel (c-C1).
    c = tl.program_id(0)

    HW = H * W

    if c < C1:
        x_ptr = x1_ptr
        C = C1
        w_ptr = w1_ptr
        b_ptr = b1_ptr
        out_c_offset = c
    else:
        x_ptr = x2_ptr
        C = C2
        w_ptr = w2_ptr
        b_ptr = b2_ptr
        out_c_offset = c

    N = B * HW

    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for bb in range(0, B):
        base = bb * C * HW + (c if c < C1 else c - C1) * HW
        for off in range(0, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v
    mean = tl.sum(total) / N
    var = tl.sum(total_sq) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + (c if c < C1 else c - C1)).to(tl.float32)
    bcast = tl.load(b_ptr + (c if c < C1 else c - C1)).to(tl.float32)

    total_c = C1 + C2
    for bb in range(0, B):
        in_base = bb * C * HW + (c if c < C1 else c - C1) * HW
        out_base = bb * total_c * HW + out_c_offset * HW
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

        _bn2d_cat_kernel[(total_c,)](
            x1, x2,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            out,
            C1, C2, B, H, W,
            eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
