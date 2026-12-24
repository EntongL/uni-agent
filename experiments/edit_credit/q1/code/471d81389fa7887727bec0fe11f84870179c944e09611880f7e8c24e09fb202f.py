import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    N_in, N_t1, N_t2, C_out, H, W,
    BLOCK: tl.constexpr,
):
    # x: [B, N_in, H, W]
    # out: [B, C_out, H, W]
    # layout: [0, N_in) -> x/divisor ; [N_in, N_in+N_t1) -> t1 ; rest -> t2
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w0 = tl.program_id(2)
    h = h0 * BLOCK + tl.arange(0, BLOCK)
    w = w0 * BLOCK + tl.arange(0, BLOCK)
    mask = (h < H)[:, None] & (w < W)[None, :]
    flat = h[:, None] * W + w[None, :]

    # region 1: scaled input
    tl.store(out_ptr + (b * C_out) * H * W + flat,
             tl.load(x_ptr + (b * N_in) * H * W + flat, mask=mask, other=0.0),
             mask=mask)

    # region 2: tensor1 (broadcast over [N_t1, H, W])
    for ci in range(0, N_t1):
        tl.store(out_ptr + (b * C_out + N_in + ci) * H * W + flat,
                 tl.load(t1_ptr + ci * H * W + flat, mask=mask, other=0.0),
                 mask=mask)

    # region 3: tensor2 (broadcast over N_t2, H, W)
    n2_start = N_in + N_t1
    for ci in range(0, N_t2):
        tl.store(out_ptr + (b * C_out + n2_start + ci) * H * W + flat,
                 tl.load(t2_ptr + ci * H * W + flat, mask=mask, other=0.0),
                 mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N_in, H, W = x.shape
        C_out = self.channels
        N_t1 = self.tensor1.shape[0]
        N_t2 = self.tensor2.shape[0]
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)
        x_scaled = x / self.divisor
        t1 = self.tensor1.expand(-1, H, W).contiguous()
        t2 = self.tensor2.expand(-1, H, W).contiguous()
        BLOCK = 32
        grid = (B, H // BLOCK, W // BLOCK)
        _div_cat_kernel[grid](
            x_scaled, t1, t2, out,
            N_in, N_t1, N_t2, C_out, H, W,
            BLOCK=BLOCK,
        )
        return out
