import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(buf_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # buf_ptr: underlying float32 storage of complex64 input, interleaved [re,im,...]
    # out_ptr: float32 output laid out as [total_elements, 2] contiguous (interleaved)
    pid = tl.program_id(0)
    row0 = pid * BLOCK
    rows = row0 + tl.arange(0, BLOCK)
    row_mask = rows < total_elements
    # load re/im as a [BLOCK, 2] tile from interleaved input storage
    in_off = 2 * rows + tl.arange(0, 2)
    in_mask = row_mask[:, None]
    tile = tl.load(buf_ptr + in_off, mask=in_mask, other=0.0)  # [BLOCK, 2]
    re = tl.reshape(tile, (BLOCK, 2))[:, 0]
    im = tl.reshape(tile, (BLOCK, 2))[:, 1]
    exp_re = tl.exp(re)
    out_real = exp_re * tl.cos(im)
    out_imag = exp_re * tl.sin(im)
    # build [BLOCK, 2] output tile
    out_tile = tl.join(out_real, out_imag)  # [BLOCK, 2]
    out_off = 2 * rows + tl.arange(0, 2)
    tl.store(out_ptr + out_off, out_tile, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        buf = x.contiguous().view(torch.float32)
        out = torch.empty(2 * n, dtype=torch.float32, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _exp_view_as_real_kernel[grid](buf, out, n, BLOCK=BLOCK)
        return out
