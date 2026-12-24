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
def _bcast_kernel(src_ptr, out_ptr, B, C, H, W, c0,
                  BLOCK_SIZE: tl.constexpr):
    # src contiguous (C,1,1); writes broadcast into out[:, c0:c0+C, :, :].
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw = H * W
    total = B * C * hw
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        t = idx % C  # in [0, C), always in-bounds
        val = tl.load(src_ptr + t, mask=mask)
        tl.store(out_ptr + c0 * hw + idx, val, mask=mask)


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

        _div_kernel[grid](x, out, C_in * H * W, divisor, BLOCK_SIZE=BLOCK)
        _bcast_kernel[grid](self.tensor1, out, B, C_mid, H, W, C_in,
                            BLOCK_SIZE=BLOCK)
        _bcast_kernel[grid](self.tensor2, out, B, C_mid, H, W, C_in + C_mid,
                            BLOCK_SIZE=BLOCK)
        return out
