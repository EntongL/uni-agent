import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    X, Y,
    N,          # rows = batch*channels (contiguous dim is seq)
    S,          # seq_length
    PAD_L,
    PAD_R,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    seg = tl.program_id(1)  # which output segment
    seg_start = seg * BLOCK_SIZE
    offs_out = seg_start + tl.arange(0, BLOCK_SIZE)

    # output width = S + PAD_L + PAD_R
    # in_pos = offs_out - PAD_L ; valid if 0 <= in_pos < S
    in_pos = offs_out - PAD_L
    valid = (in_pos >= 0) & (in_pos < S) & (offs_out < (S + PAD_L + PAD_R))

    base = X + row * S
    vals = tl.load(base + in_pos, mask=valid & (in_pos >= 0), other=0.0)
    vals = tl.maximum(vals, 0.0)
    vals = tl.where(valid, vals, 0.0)

    out_base = Y + row * (S + PAD_L + PAD_R)
    tl.store(out_base + offs_out, vals, mask=offs_out < (S + PAD_L + PAD_R))


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.PAD_L = 2
        self.PAD_R = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, S = x.shape
        N = B * C
        out_w = S + self.PAD_L + self.PAD_R
        y = torch.empty((B, C, out_w), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        segs = triton.cdiv(out_w, BLOCK_SIZE)
        grid = (N, segs)
        _relu_pad1d_kernel[grid](
            x, y, N, S, self.PAD_L, self.PAD_R, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
