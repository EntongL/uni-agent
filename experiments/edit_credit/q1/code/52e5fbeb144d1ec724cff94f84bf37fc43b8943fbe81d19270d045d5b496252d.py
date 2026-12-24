import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT,
                      L, Lout,
                      PAD_LEFT: tl.constexpr,
                      PAD_VAL: tl.constexpr):
    b = tl.program_id(0)
    col = tl.program_id(1)
    src = col - PAD_LEFT
    is_pad = src < 0
    # clamp to a valid in-bounds column (0) to keep every load legal; select by computed mask
    csrc = tl.where(is_pad, 0, src)
    x_val = tl.where(is_pad, PAD_VAL, tl.load(X + b * L + csrc))
    o = tl.cos(x_val)
    tl.store(OUT + b * Lout + col, o)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding_size = tuple(int(v) for v in padding_size)
        self.padding_value = float(padding_value)

    def forward(self, x):
        pad_l, pad_r = self.padding_size
        B, L = x.shape
        Lout = L + pad_l + pad_r
        x = x.contiguous()
        out = torch.empty((B, Lout), dtype=x.dtype, device=x.device)
        grid = (B, Lout)
        _pad1d_cos_kernel[grid](x, out, L, Lout, pad_l, self.padding_value)
        return out
