import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    x_ptr,
    sign_ptr,
    out_ptr,
    B, C, H, W,
    OH, OW,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Fused sign(x * sign[c]) followed by nearest-neighbor upsample by `scale`.
    # One Triton launch computes the whole reference op; no nn.Upsample call.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # decompose flat output index into (b, c, oh, ow)
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    b = tmp // C

    # nearest-neighbor source coordinate (scale = OH // H == OW // W)
    ih = oh // (OH // H)
    iw = ow // (OW // W)
    src = ((b * C + c) * H + ih) * W + iw

    x = tl.load(x_ptr + src, mask=mask)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s = self.upscale_factor
        OH = H * s
        OW = W * s
        N = B * C * OH * OW
        # Allocate the output on the SAME device as the input so the Triton
        # kernel (launched on x's device) writes into a valid, initialized
        # buffer.  A default-device buffer here is uninitialized on the NPU
        # backend and yields garbage/zeros/sign-flips.
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_upsample_kernel[grid](
            x, self.sign, out, B, C, H, W, OH, OW, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
