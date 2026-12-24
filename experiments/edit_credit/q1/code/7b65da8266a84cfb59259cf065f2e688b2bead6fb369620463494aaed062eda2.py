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
    # grid: (C1 + C2,)  program c handles one output channel.
    # c in [0, C1) -> from x1 channel c ; else from x2 channel (c - C1).
    c = tl.program_id(0)
    HW = H * W
    N = B * HW
    total_c = C1 + C2

    is_first = c < C1
    src_c = tl.where(is_first, c, c - C1)
    src_C = tl.where(is_first, C1, C2)

    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for bb in range(0, B):
        base = bb * src_C * HW + src_c * HW
        for off in range(0, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            if is_first:
                v = tl.load(x1_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            else:
                v = tl.load(x2_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v
    mean = tl.sum(total) / N
    var = tl.sum(total_sq) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    if is_first:
        w = tl.load(w1_ptr + src_c).to(tl.float32)
        bcast = tl.load(b1_ptr + src_c).to(tl.float32)
    else:
        w = tl.load(w2_ptr + src_c).to(tl.float32)
        bcast = tl.load(b2_ptr + src_c).to(tl.float32)

    for bb in range(0, B):
        in_base = bb * src_C * HW + src_c * HW
        out_base = bb * total_c * HW + c * HW
        for off in range(0, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            if is_first:
                v = tl.load(x1_ptr + in_base + idx, mask=mask, other=0.0).to(tl.float32)
            else:
                v = tl.load(x2_ptr + in_base + idx, mask=mask, other=0.0).to(tl.float32)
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
