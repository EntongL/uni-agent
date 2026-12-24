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
    pid = tl.program_id(0)
    n = pid // C_out
    c = pid % C_out

    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW

    if c < C1:
        src_c = c
        base = x1_ptr
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
        C_in = C1
    else:
        src_c = c - C1
        base = x2_ptr
        w = tl.load(w2_ptr + src_c)
        bias = tl.load(b2_ptr + src_c)
        C_in = C2

    total = tl.zeros([BLOCK_HW], dtype=base.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(base + (nn * C_in + src_c) * HW + hw_off, mask=mask, other=0.0)
        total += xb
    mean = tl.sum(total) / (N * HW)

    var_sum = tl.zeros([BLOCK_HW], dtype=base.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(base + (nn * C_in + src_c) * HW + hw_off, mask=mask, other=0.0)
        d = xb - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = w * rstd
    shift = bias - mean * scale

    x = tl.load(base + (n * C_in + src_c) * HW + hw_off, mask=mask, other=0.0)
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
