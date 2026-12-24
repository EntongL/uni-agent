import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_clamp_kernel(x_ptr, out_ptr, seq_length, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < seq_length
    base = row * seq_length
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0)
    c = tl.minimum(tl.maximum(c, 0.0), 1.0)
    tl.store(out_ptr + base + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        seq_length = x.shape[-1]
        rows = x.numel() // seq_length
        BLOCK = triton.next_power_of_2(seq_length)
        grid = (rows,)
        _cumsum_clamp_kernel[grid](x, out, seq_length, BLOCK=BLOCK)
        return out
