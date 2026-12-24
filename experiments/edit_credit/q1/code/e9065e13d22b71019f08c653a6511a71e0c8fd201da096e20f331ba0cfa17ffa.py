import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_kernel(
    x_ptr,
    sign_ptr,
    out_ptr,
    N,
    C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # decompose flat index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C

    x = tl.load(x_ptr + offs, mask=mask)
    sgn = tl.load(sign_ptr + c, mask=mask)
    prod = x * sgn
    val = tl.where(prod > 0, 1.0, tl.where(prod < 0, -1.0, 0.0))
    tl.store(out_ptr + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))
        self.upsample = nn.Upsample(scale_factor=upscale_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = B * C * H * W
        # Allocate the output on the SAME device as the input so the Triton
        # kernel (launched on x's device) writes into a valid, initialized
        # buffer.  A default-device buffer here is uninitialized on the NPU
        # backend and yields garbage/zeros/sign-flips.
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_kernel[grid](x, self.sign, out, N, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return self.upsample(out)
