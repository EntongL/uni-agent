import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_in, C_out, HW, out_channel_offset,
    BLOCK_HW: tl.constexpr,
):
    # Train-mode BatchNorm2d: normalize each channel using batch mean/var.
    # x: (N, C_in, HW) contiguous. out: (N, C_out, HW) contiguous.
    pid = tl.program_id(0)
    n = pid // C_in
    c = pid % C_in

    # compute batch mean/var over n and hw for channel c
    base = (n * C_in + c) * HW
    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW
    x = tl.load(x_ptr + base + hw_off, mask=mask, other=0.0)
    # need full batch reduction: loop over all n for this channel
    total = tl.zeros([BLOCK_HW], dtype=x.dtype)
    cnt = 0
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        total += xb
        cnt += 1
    mean = tl.sum(total) / (N * HW)
    # variance
    diff = x - mean
    var = tl.sum(diff * diff) / (N * HW)
    # recompute using full batch for var
    var_sum = tl.zeros([BLOCK_HW], dtype=x.dtype)
    for nn in range(N):
        xb = tl.load(x_ptr + (nn * C_in + c) * HW + hw_off, mask=mask, other=0.0)
        d = xb - mean
        var_sum += d * d
    var = tl.sum(var_sum) / (N * HW)

    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = weight * rstd
    shift = bias - mean * scale

    out_base = (n * C_out + (c + out_channel_offset)) * HW
    y = x * scale + shift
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

        BLOCK_HW = 128
        _bn_normalize_kernel[(N * C1,)](
            x1, self.bn1.weight, self.bn1.bias, out,
            N, C1, C_out, HW, 0, BLOCK_HW=BLOCK_HW,
        )
        _bn_normalize_kernel[(N * C2,)](
            x2, self.bn2.weight, self.bn2.bias, out,
            N, C2, C_out, HW, C1, BLOCK_HW=BLOCK_HW,
        )
        return out
