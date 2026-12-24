import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_view_as_complex_kernel(
    x_ptr, out_ptr,
    batch_size, num_features, chunk_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    base = row * num_features
    offs = tl.arange(0, BLOCK)
    mask = offs < chunk_size
    re = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    im = tl.load(x_ptr + base + chunk_size + offs, mask=mask, other=0.0)
    # complex64 layout: interleaved (re, im) pairs in a float32 buffer
    out_base = row * chunk_size * 2
    tl.store(out_ptr + out_base + offs * 2, re, mask=mask)
    tl.store(out_ptr + out_base + offs * 2 + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, chunk_size):
        super().__init__()
        self.chunk_size = chunk_size

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_features = x.shape
        chunk_size = self.chunk_size
        buf = torch.empty((batch_size, chunk_size * 2), dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (batch_size,)
        _split_view_as_complex_kernel[grid](
            x, buf, batch_size, num_features, chunk_size,
            BLOCK=BLOCK,
        )
        return buf.view(torch.complex64)
