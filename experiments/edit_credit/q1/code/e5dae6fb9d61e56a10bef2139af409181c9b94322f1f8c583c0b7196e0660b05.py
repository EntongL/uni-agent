import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(
    x, out,
    weight, bias,
    N, C, HW,
    eps,
    BLOCK: tl.constexpr,
):
    # Grid: (C,) — one program per channel
    # Each program computes batch stats for its channel, then normalizes all N planes.
    c = tl.program_id(0)

    # Phase 1: compute sum and sumsq over all N*HW elements for this channel
    total = N * HW
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        val = tl.load(x + c * HW + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val

    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    # unbiased correction (BatchNorm training mode)
    var = var * total / (total - 1)
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight + c)
    b = tl.load(bias + c)

    # Phase 2: normalize all N planes for this channel
    for n in range(0, N):
        base = (n * C + c) * HW
        for start in range(0, HW, BLOCK):
            s = start + tl.arange(0, BLOCK)
            mask = s < HW
            val = tl.load(x + base + s, mask=mask, other=0.0).to(tl.float32)
            y = (val - mean) * rstd * w + b
            tl.store(out + base + s, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        N, F1, H, W = x1.shape
        F2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, F1 + F2, H, W), dtype=x1.dtype, device=x1.device)
        eps = self.bn1.eps

        # Normalize x1 into out[:, 0:F1, :, :]
        _bn_train_kernel[(F1,)](
            x1, out,
            self.bn1.weight, self.bn1.bias,
            N, F1, HW, eps,
            BLOCK=1024,
        )

        # Normalize x2 into out[:, F1:F1+F2, :, :]
        # out offset for x2: channel c in x2 maps to channel F1+c in out
        # We pass a pointer offset by F1*HW per plane
        out2 = out[:, F1:, :, :]
        _bn_train_kernel[(F2,)](
            x2, out2,
            self.bn2.weight, self.bn2.bias,
            N, F2, HW, eps,
            BLOCK=1024,
        )
        return out
