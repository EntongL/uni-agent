import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_x1_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, C_out, HW,
    BLOCK_HW: tl.constexpr,
):
    # Train-mode BatchNorm2d on x1, write into out channels [0, C_in).
    pid = tl.program_id(0)
    n = pid // C_in
    c = pid % C_in

    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW

    total = tl.zeros([BLOCK_HW], dtype=x_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        total += xb
    mean = tl.sum(total) / (N * HW)

    var_sum = tl.zeros([BLOCK_HW], dtype=x_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        d = xb - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    w = tl.load(w_ptr + c)
    bias = tl.load(b_ptr + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = w * rstd
    shift = bias - mean * scale

    x = tl.load(x_ptr + (n * C_in + c) * HW + hw_off, mask=mask, other=0.0)
    y = x * scale + shift
    out_base = (n * C_out + c) * HW
    tl.store(out_ptr + out_base + hw_off, y, mask=mask)


@triton.jit
def _bn_x2_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, C_out, HW, c_offset,
    BLOCK_HW: tl.constexpr,
):
    # Train-mode BatchNorm2d on x2, write into out channels [c_offset, c_offset+C_in).
    pid = tl.program_id(0)
    n = pid // C_in
    c = pid % C_in

    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW

    total = tl.zeros([BLOCK_HW], dtype=x_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        total += xb
    mean = tl.sum(total) / (N * HW)

    var_sum = tl.zeros([BLOCK_HW], dtype=x_ptr.dtype.element_ty)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        d = xb - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    w = tl.load(w_ptr + c)
    bias = tl.load(b_ptr + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = w * rstd
    shift = bias - mean * scale

    x = tl.load(x_ptr + (n * C_in + c) * HW + hw_off, mask=mask, other=0.0)
    y = x * scale + shift
    out_base = (n * C_out + (c + c_offset)) * HW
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
        _bn_x1_kernel[(N * C1,)](
            x1, self.bn1.weight, self.bn1.bias, out,
            N, C1, C_out, HW, BLOCK_HW=BLOCK_HW,
        )
        _bn_x2_kernel[(N * C2,)](
            x2, self.bn2.weight, self.bn2.bias, out,
            N, C2, C_out, HW, C1, BLOCK_HW=BLOCK_HW,
        )
        return out
