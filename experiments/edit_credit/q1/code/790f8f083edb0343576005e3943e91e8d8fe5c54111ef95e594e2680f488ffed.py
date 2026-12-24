import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, w1_ptr, b1_ptr,
    x2_ptr, w2_ptr, b2_ptr,
    out_ptr,
    N, C1, C2, C_out, HW,
    BLOCK_HW: tl.constexpr,
):
    # Single kernel: each program handles one output channel (0..C_out).
    # Channels [0, C1) come from x1/bn1; channels [C1, C_out) come from x2/bn2.
    # Branch-free: load from both sources with clamped in-bounds indices and
    # select with tl.where, avoiding pointer phi-nodes across an if/else.
    pid = tl.program_id(0)
    n = pid // C_out
    c = pid % C_out

    is_x1 = c < C1
    c1 = tl.where(is_x1, c, 0)          # in-bounds index into x1 channels
    c2 = tl.where(is_x1, 0, c - C1)     # in-bounds index into x2 channels

    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW

    w = tl.where(is_x1, tl.load(w1_ptr + c1), tl.load(w2_ptr + c2))
    bias = tl.where(is_x1, tl.load(b1_ptr + c1), tl.load(b2_ptr + c2))

    total = tl.zeros([BLOCK_HW], dtype=tl.float32)
    for nn in range(N):
        v1 = tl.load(x1_ptr + (nn * C1 + c1) * HW + hw_off, mask=mask, other=0.0)
        v2 = tl.load(x2_ptr + (nn * C2 + c2) * HW + hw_off, mask=mask, other=0.0)
        total += tl.where(is_x1, v1, v2)
    mean = tl.sum(total) / (N * HW)

    var_sum = tl.zeros([BLOCK_HW], dtype=tl.float32)
    for nn in range(N):
        v1 = tl.load(x1_ptr + (nn * C1 + c1) * HW + hw_off, mask=mask, other=0.0)
        v2 = tl.load(x2_ptr + (nn * C2 + c2) * HW + hw_off, mask=mask, other=0.0)
        v = tl.where(is_x1, v1, v2)
        d = v - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = w * rstd
    shift = bias - mean * scale

    v1 = tl.load(x1_ptr + (n * C1 + c1) * HW + hw_off, mask=mask, other=0.0)
    v2 = tl.load(x2_ptr + (n * C2 + c2) * HW + hw_off, mask=mask, other=0.0)
    x = tl.where(is_x1, v1, v2)
    y = x * scale + shift
    out_base = (n * C_out + c) * HW
    tl.store(out_ptr + out_base + hw_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.height = 32
        self.width = 32

    def forward(self, x1, x2):
        N = x1.shape[0]
        C1 = self.num_features1
        C2 = self.num_features2
        C_out = C1 + C2
        HW = self.height * self.width

        out = torch.empty((N, C_out, self.height, self.width),
                          device=x1.device, dtype=x1.dtype)

        BLOCK_HW = 1024
        _bn_cat_kernel[(N * C_out,)](
            x1, self.bn1.weight, self.bn1.bias,
            x2, self.bn2.weight, self.bn2.bias,
            out,
            N, C1, C2, C_out, HW, BLOCK_HW=BLOCK_HW,
        )
        return out
