import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    C, H, W,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (C, B)  each program normalizes one (channel, batch) plane
    c = tl.program_id(0)
    b = tl.program_id(1)

    HW = H * W
    base = b * C * HW + c * HW

    # compute mean and var over the H*W plane
    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += v
        total_sq += v * v
    mean = tl.sum(total) / HW
    var = tl.sum(total_sq) / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    bcast = tl.load(bias_ptr + c).to(tl.float32)

    for off in range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + bcast
        tl.store(out_ptr + base + idx, y, mask=mask)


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
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        eps = 1e-5
        BLOCK_HW = 1024

        _bn2d_kernel[(C1, B)](
            x1, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            out,
            C1, H, W, eps,
            BLOCK_HW=BLOCK_HW,
        )
        _bn2d_kernel[(C2, B)](
            x2, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            out[:, C1:],
            C2, H, W, eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
