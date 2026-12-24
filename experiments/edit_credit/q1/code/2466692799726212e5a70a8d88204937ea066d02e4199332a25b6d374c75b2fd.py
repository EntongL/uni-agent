import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                    B, C_in, C_mid, C_out, H, W,
                    divisor,
                    BLOCK_SIZE: tl.constexpr):
    # Single fused kernel producing out (B, C_out, H, W):
    #   out[:, :C_in]         = x / divisor
    #   out[:, C_in:..+C_mid] = tensor1 (C_mid,1,1) broadcast
    #   out[:, ..+C_mid:]     = tensor2 (C_mid,1,1) broadcast
    # x contiguous (B, C_in, H, W); t1/t2 contiguous 1-D (C_mid,).
    # Every masked lane is forced to a valid in-bounds index.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw = H * W
    total = B * C_out * hw
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total

        b = idx // (C_out * hw)
        r = idx - b * (C_out * hw)
        c = r // hw
        hw_off = r - c * hw

        is_x = c < C_in
        is_t1 = (c >= C_in) & (c < C_in + C_mid)
        is_t2 = c >= (C_in + C_mid)

        # region 1: x / divisor  (x flat offset = b*(C_in*hw) + c*hw + hw_off)
        x_off = b * (C_in * hw) + c * hw + hw_off
        x_off = x_off | tl.where(mask & is_x, 0, total)
        val_x = tl.load(x_ptr + x_off, mask=mask & is_x) / divisor

        # region 2/3: broadcast scalar from the 1-D parameter tensors, in [0, C_mid)
        t1c = tl.maximum(c - C_in, 0)
        t1c = t1c | tl.where(mask & is_t1, 0, C_mid)
        t2c = tl.maximum(c - C_in - C_mid, 0)
        t2c = t2c | tl.where(mask & is_t2, 0, C_mid)
        val_t1 = tl.load(t1_ptr + t1c, mask=mask & is_t1)
        val_t2 = tl.load(t2_ptr + t2c, mask=mask & is_t2)

        val = tl.where(is_x, val_x, tl.where(is_t1, val_t1, val_t2))
        tl.store(out_ptr + idx, val, mask=mask)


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
        divisor = float(self.divisor)

        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](x, self.tensor1, self.tensor2, out,
                              B, C_in, C_mid, C_out, H, W, divisor,
                              BLOCK_SIZE=BLOCK)
        return out
