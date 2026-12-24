import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, B, C_in, C_mid, HW,
                    divisor,
                    BLOCK_SIZE: tl.constexpr):
    # out is (B, C_in + 2*C_mid, H, W).
    #   out[:, :C_in, :, :]        = x / divisor          (contiguous copy)
    #   out[:, C_in : C_in+C_mid]  = broadcast of t1 (C_mid,1,1)
    #   out[:, C_in+C_mid : end]   = broadcast of t2 (C_mid,1,1)
    # Flat index decomposition:  i = ((b*C + c)*HW) + hw
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * (C_in + 2 * C_mid) * HW
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        b = idx // (HW * (C_in + 2 * C_mid))
        r = idx % (HW * (C_in + 2 * C_mid))
        c = r // HW
        hw = r % HW
        out_idx = b * HW * (C_in + 2 * C_mid) + r
        if c < C_in:
            val = tl.load(x_ptr + b * C_in * HW + c * HW + hw, mask=mask) / divisor
        elif c < C_in + C_mid:
            val = tl.load(t1_ptr + (c - C_in), mask=mask)
        else:
            val = tl.load(t2_ptr + (c - C_in - C_mid), mask=mask)
        tl.store(out_ptr + out_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_mid = self.channels - C_in
        C_out = C_in + 2 * C_mid
        HW = H * W

        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)
        divisor = x.new_tensor(float(self.divisor))

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](x, self.tensor1, self.tensor2, out,
                              B, C_in, C_mid, HW, divisor,
                              BLOCK_SIZE=BLOCK)
        return out
