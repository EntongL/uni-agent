import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    n1, n2, H, W,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane for one of the inputs.
    pid = tl.program_id(0)
    if pid < (n1 * H * W):
        # x1 plane
        b = pid // (H * W)
        rem = pid % (H * W)
        c = rem // W
        hw = rem % W
        x = tl.load(x1_ptr + (b * n1 + c) * H * W + hw)
        mean = tl.load(x1_ptr + n1 * H * W + c)
        rstd = tl.load(x1_ptr + n1 * H * W + n1 + c)
        w = tl.load(x1_ptr + n1 * H * W + 2 * n1 + c)
        bpar = tl.load(x1_ptr + n1 * H * W + 3 * n1 + c)
        y = (x - mean) * rstd * w + bpar
        out_off = (b * (n1 + n2) + c) * H * W + hw
        tl.store(out_ptr + out_off, y)
    else:
        pid2 = pid - (n1 * H * W)
        b = pid2 // (H * W)
        rem = pid2 % (H * W)
        c = rem // W
        hw = rem % W
        x = tl.load(x2_ptr + (b * n2 + c) * H * W + hw)
        mean = tl.load(x2_ptr + n2 * H * W + c)
        rstd = tl.load(x2_ptr + n2 * H * W + n2 + c)
        w = tl.load(x2_ptr + n2 * H * W + 2 * n2 + c)
        bpar = tl.load(x2_ptr + n2 * H * W + 3 * n2 + c)
        y = (x - mean) * rstd * w + bpar
        out_off = (b * (n1 + n2) + (n1 + c)) * H * W + hw
        tl.store(out_ptr + out_off, y)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = self.bn1(x1)
        x2 = self.bn2(x2)
        B, n1, H, W = x1.shape
        n2 = x2.shape[1]
        out = torch.empty((B, n1 + n2, H, W), device=x1.device, dtype=x1.dtype)
        # Pack per-channel stats into the trailing of a flattened copy.
        dev = x1.device
        s1 = torch.cat([
            self.bn1.running_mean.to(x1.dtype).reshape(-1),
            (self.bn1.running_var.to(x1.dtype).reshape(-1) + self.bn1.eps).rsqrt(),
            self.bn1.weight.to(x1.dtype).reshape(-1),
            self.bn1.bias.to(x1.dtype).reshape(-1),
        ]).contiguous()
        s2 = torch.cat([
            self.bn2.running_mean.to(x2.dtype).reshape(-1),
            (self.bn2.running_var.to(x2.dtype).reshape(-1) + self.bn2.eps).rsqrt(),
            self.bn2.weight.to(x2.dtype).reshape(-1),
            self.bn2.bias.to(x2.dtype).reshape(-1),
        ]).contiguous()
        x1p = torch.cat([x1.reshape(-1), s1]).contiguous()
        x2p = torch.cat([x2.reshape(-1), s2]).contiguous()
        grid = (n1 * H * W + n2 * H * W,)
        _bn_cat_kernel[grid](x1p, x2p, out, n1, n2, H, W, BLOCK=1)
        return out
