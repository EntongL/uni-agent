import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, out_ptr, C_in, H, W, divisor,
                BLOCK_SIZE: tl.constexpr):
    # x and out are both contiguous (B, C_in, H, W); x is the prefix of out.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = C_in * H * W
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        val = tl.load(x_ptr + idx, mask=mask) / divisor
        tl.store(out_ptr + idx, val, mask=mask)


@triton.jit
def _bcast_kernel(src_ptr, out_ptr, B, C, H, W, c0,
                  BLOCK_SIZE: tl.constexpr):
    # src is a contiguous (C, 1, 1) tensor; out is the full (B, C_out, H, W) tensor.
    # Writes the broadcast of src into out[:, c0 : c0 + C, :, :].
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw = H * W
    total = B * C * hw
    for start in range(pid, total, nprog):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        c = (idx // hw) % C
        val = tl.load(src_ptr + c, mask=mask)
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

        # region 1: x / divisor -> out[:, :C_in]
        _div_kernel[grid](x, out, C_in, H, W, divisor, BLOCK_SIZE=BLOCK)

        # region 2: tensor1 broadcast -> out[:, C_in : C_in+C_mid]
        _bcast_kernel[grid](self.tensor1, out, B, C_mid, H, W, C_in,
                            BLOCK_SIZE=BLOCK)

        # region 3: tensor2 broadcast -> out[:, C_in+C_mid : ]
        _bcast_kernel[grid](self.tensor2, out, B, C_mid, H, W, C_in + C_mid,
                            BLOCK_SIZE=BLOCK)

        return out
