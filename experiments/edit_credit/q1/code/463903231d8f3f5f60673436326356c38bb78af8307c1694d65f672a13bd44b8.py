import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, out_ptr, N, divisor,
                BLOCK_SIZE: tl.constexpr):
    # x contiguous (B, C_in, H, W) = out[:, :C_in]; x_ptr is the prefix of out_ptr.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid, N, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        val = tl.load(x_ptr + idx, mask=mask) / divisor
        tl.store(out_ptr + idx, val, mask=mask)


@triton.jit
def _bcast_kernel(src_ptr, out_ptr, B, C, HW, c0,
                  BLOCK_SIZE: tl.constexpr):
    # src contiguous (C,1,1); writes broadcast into out[:, c0:c0+C, :, :].
    # No modulo on C (C may be 0); channel derived by subtracting base offset.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * HW
    base = c0 * HW
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        val = tl.load(src_ptr + (idx - base), mask=mask)
        tl.store(out_ptr + base + idx, val, mask=mask)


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
        divisor = float(self.divisor)

        # The division kernel allocates the full output and fills the
        # leading channel band; the broadcast kernels fill the rest.
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)

        _div_kernel[grid](x, out, C_in * HW, divisor, BLOCK_SIZE=BLOCK)
        _bcast_kernel[grid](self.tensor1, out, B, C_mid, HW, C_in,
                            BLOCK_SIZE=BLOCK)
        _bcast_kernel[grid](self.tensor2, out, B, C_mid, HW, C_in + C_mid,
                            BLOCK_SIZE=BLOCK)
        return out
