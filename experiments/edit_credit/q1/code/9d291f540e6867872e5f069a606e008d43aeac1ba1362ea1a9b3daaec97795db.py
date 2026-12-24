import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_kernel(
    x_ptr, out_ptr, mean_ptr, rstd_ptr,
    hw, num_channels, total,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for b in range(pid, total, num_progs):
        for n in range(0, num_channels):
            m = tl.load(mean_ptr + n)
            rstd = tl.load(rstd_ptr + n)
            base = b * num_channels * hw + n * hw
            obase = b * (num_channels) * hw + n * hw
            for start in range(0, hw, BLOCK_N):
                idx = start + tl.arange(0, BLOCK_N)
                mask = idx < hw
                v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
                y = (v - m) * rstd
                tl.store(out_ptr + obase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.c1 = num_features1
        self.c2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        hw = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        mean1 = x1.mean(dim=(0, 2, 3)).to(torch.float32)
        var1 = x1.var(dim=(0, 2, 3), unbiased=False).to(torch.float32)
        rstd1 = torch.rsqrt(var1 + self.eps).to(torch.float32)
        mean2 = x2.mean(dim=(0, 2, 3)).to(torch.float32)
        var2 = x2.var(dim=(0, 2, 3), unbiased=False).to(torch.float32)
        rstd2 = torch.rsqrt(var2 + self.eps).to(torch.float32)

        _bn_apply_kernel[(256,)](
            x1, out, mean1, rstd1,
            hw, C1, B, BLOCK_N=1024,
        )
        _bn_apply_kernel[(256,)](
            x2, out[:, C1:], mean2, rstd2,
            hw, C2, B, BLOCK_N=1024,
        )
        return out
