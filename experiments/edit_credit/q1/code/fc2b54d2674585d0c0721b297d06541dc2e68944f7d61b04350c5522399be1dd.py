import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(Xp, Op,
                        B, C, S, HC, OUT_COLS,
                        BLOCK_SIZE: tl.constexpr):
    # each program handles one row b and a tile of OUT_COLS
    b = tl.program_id(0)
    tile = tl.program_id(1)

    base_out = b * OUT_COLS
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < OUT_COLS

    # j in [0, OUT_COLS): i = j // S, s = j % S
    j = offs
    i = j // S
    s = j - i * S

    # x[b, i, s] offset: b*C*S + i*S + s
    val_off = b * (C * S) + i * S + s
    # x[b, i+HC, s] offset
    gate_off = b * (C * S) + (i + HC) * S + s

    val = tl.load(Xp + val_off, mask=mask)
    gate = tl.load(Xp + gate_off, mask=mask)

    sig = tl.sigmoid(gate)
    res = val * sig

    tl.store(Op + base_out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, C, S = x.shape
        HC = C // 2
        OUT_COLS = HC * S
        out = torch.empty((B, OUT_COLS), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        num_tiles = triton.cdiv(OUT_COLS, BLOCK_SIZE)
        grid = (B, num_tiles)
        _glu_flatten_kernel[grid](x, out, B, C, S, HC, OUT_COLS,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
