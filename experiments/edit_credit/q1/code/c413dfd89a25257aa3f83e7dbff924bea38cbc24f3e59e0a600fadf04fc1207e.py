import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr, out_ptr,
    C_in, C_out, HW, out_channel_offset,
    BLOCK_HW: tl.constexpr,
):
    # x: (N, C_in, HW) contiguous
    # out: (N, C_out, HW) contiguous, writing into channels [out_channel_offset, ...)
    # out[n, c, hw] = (x[n, c, hw] - mean[c]) * rstd[c] * weight[c] + bias[c]
    n = tl.program_id(0)
    c = tl.program_id(1)

    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    scale = weight * rstd
    shift = bias - mean * scale

    in_base = (n * C_in + c) * HW
    out_base = (n * C_out + (c + out_channel_offset)) * HW
    hw_off = tl.arange(0, BLOCK_HW)
    mask = hw_off < HW
    x = tl.load(x_ptr + in_base + hw_off, mask=mask)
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
        _bn_normalize_kernel[(N, C1)](
            x1, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var, out,
            C1, C_out, HW, 0, BLOCK_HW=BLOCK_HW,
        )
        _bn_normalize_kernel[(N, C2)](
            x2, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var, out,
            C2, C_out, HW, C1, BLOCK_HW=BLOCK_HW,
        )
        return out
