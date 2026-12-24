import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_fmod_kernel(x_ptr, out_ptr, seq_length, pad_left, pad_right, divisor, BLOCK: tl.constexpr):
    out_len = seq_length + pad_left + pad_right
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < out_len
    src = offs - pad_left
    x_mask = mask & (src >= 0) & (src < seq_length)
    vals = tl.load(x_ptr + src, mask=x_mask, other=0.0)
    d = divisor.to(vals.dtype)
    # fmod via floor with sign correction for negative values
    q = tl.floor(vals / d)
    result = vals - q * d
    # For negative vals, floor gives floor division; fmod needs trunc division.
    # When vals < 0 and result != 0, add d to convert floor-rem to fmod.
    result = tl.where((vals < 0) & (result != 0), result + d, result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_size, divisor):
        super().__init__()
        self.pad_left = pad_size[0]
        self.pad_right = pad_size[1]
        self.divisor = divisor

    def forward(self, x):
        seq_length = x.shape[-1]
        out_len = seq_length + self.pad_left + self.pad_right
        out = torch.empty(x.shape[:-1] + (out_len,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(out_len, BLOCK),)
        _pad_fmod_kernel[grid](
            x, out, seq_length, self.pad_left, self.pad_right, self.divisor,
            BLOCK=BLOCK,
        )
        return out
