import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    X, Sign, Out,
    C, Hin, Win, Hout, Wout, sf,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    # row = (b*C + c)*Hout + h_out
    bh = row // Hout          # b*C + c
    h_out = row % Hout
    c = bh % C
    h_in = h_out // sf
    in_base = (bh * Hin + h_in) * Win
    s_val = tl.load(Sign + c)

    ow = tl.arange(0, BLOCK_W)
    mask = ow < Wout
    w_in = ow // sf
    xval = tl.load(X + in_base + w_in, mask=mask)
    prod = xval * s_val
    sgn = tl.where(prod < 0, -1.0, tl.where(prod > 0, 1.0, 0.0))
    out_base = row * Wout
    tl.store(Out + out_base + ow, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Hin, Win = x.shape
        sf = self.upscale_factor
        Hout = Hin * sf
        Wout = Win * sf
        out = torch.empty((B, C, Hout, Wout), device=x.device, dtype=x.dtype)
        sign_flat = self.sign.reshape(C)
        ROWS = B * C * Hout
        BLOCK_W = triton.next_power_of_2(Wout)
        _sign_upsample_kernel[(ROWS,)](
            x, sign_flat, out,
            C, Hin, Win, Hout, Wout, sf,
            BLOCK_W=BLOCK_W,
        )
        return out
