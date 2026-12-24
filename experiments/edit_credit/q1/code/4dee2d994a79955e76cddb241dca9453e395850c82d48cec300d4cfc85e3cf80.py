import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    N, C1, C2, HW,
    BLOCK_HW: tl.constexpr,
):
    # Single kernel: train-mode BatchNorm2d on x1 and x2, then concat along channel.
    # out: (N, C1+C2, HW) contiguous.
    # pid maps to (n, c_out) where c_out in [0, C1+C2).
    pid = tl.program_id(0)
    C_out = C1 + C2
    n = pid // C_out
    c_out = pid % C_out

    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW

    if c_out < C1:
        c = c_out
        x_ptr = x1_ptr
        C_in = C1
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
    else:
        c = c_out - C1
        x_ptr = x2_ptr
        C_in = C2
        w = tl.load(w2_ptr + c)
        bias = tl.load(b2_ptr + c)

    # batch mean over all n and hw for this channel
    total = tl.zeros([BLOCK_HW], dtype=x1_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        total += xb
    mean = tl.sum(total) / (N * HW)

    # batch population variance
    var_sum = tl.zeros([BLOCK_HW], dtype=x1_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        d = xb - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = w * rstd
    shift = bias - mean * scale

    x = tl.load(x_ptr + (n * C_in + c) * HW + hw_off, mask=mask, other=0.0)
    y = x * scale + shift
    out_base = (n * C_out + c_out) * HW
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
            x1, x2, self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias, out,
            N, C1, C2, HW, BLOCK_HW=BLOCK_HW,
        )
        return out
