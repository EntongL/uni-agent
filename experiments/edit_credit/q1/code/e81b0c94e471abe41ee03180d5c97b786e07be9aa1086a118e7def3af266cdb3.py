import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_row_kernel(
    X, OUT,
    L, L_out,
    pad_l,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)  # row index over B*C; each row contiguous
    src_row = X + r * L
    dst_row = OUT + r * L_out
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < L_out
    in_pos = offs - pad_l
    in_valid = (in_pos >= 0) & (in_pos < L)
    val = tl.load(src_row + in_pos, mask=mask & in_valid, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(dst_row + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        pad_l, pad_r = 2, 2
        L_out = L + pad_l + pad_r
        x = x.contiguous()
        out = torch.empty((B, C, L_out), dtype=x.dtype, device=x.device)

        grid = (B * C,)
        _relu_pad_row_kernel[grid](
            x, out,
            L, L_out,
            pad_l,
            BLOCK_SIZE=triton.next_power_of_2(L_out),
        )
        return out
