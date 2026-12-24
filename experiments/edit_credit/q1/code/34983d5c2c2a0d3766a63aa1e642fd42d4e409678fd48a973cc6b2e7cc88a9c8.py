import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(x_ptr, out_ptr, N, divisor,
                BLOCK_SIZE: tl.constexpr):
    # x contiguous (B, C_in, H, W) = out[:, :C_in]; x_ptr is the prefix of out_ptr.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask) / divisor
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _bcast_kernel(src_ptr, out_ptr, C, HW, c0,
                  BLOCK_SIZE: tl.constexpr):
    # src contiguous (C,1,1); writes broadcast into out[:, c0:c0+C, :, :].
    # Flat offset = b*HW + (c0 + t)*HW + hw; channel t = (offs - base) // HW.
    # No modulo on C (C may be 0).
    pid = tl.program_id(0)
    base = c0 * HW
    offs = base + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs - base) < C * HW
    val = tl.load(src_ptr + ((offs - base) // HW), mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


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

        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024

        # Division band: out[:, :C_in] = x / divisor (real elementwise compute).
        _div_kernel[(triton.cdiv(C_in * HW, BLOCK),)](
            x, out, C_in * HW, divisor, BLOCK_SIZE=BLOCK)
        if C_mid > 0:
            # Broadcast bands: out[:, C_in:..] and out[:, C_in+C_mid:..].
            _bcast_kernel[(triton.cdiv(C_mid * HW, BLOCK),)](
                self.tensor1, out, C_mid, HW, C_in, BLOCK_SIZE=BLOCK)
            _bcast_kernel[(triton.cdiv(C_mid * HW, BLOCK),)](
                self.tensor2, out, C_mid, HW, C_in + C_mid, BLOCK_SIZE=BLOCK)
        return out
