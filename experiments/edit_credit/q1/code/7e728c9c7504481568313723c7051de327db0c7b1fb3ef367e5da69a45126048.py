import torch
import triton
import triton.language as tl


@triton.jit
def _tril_isinf_kernel(x_ptr, out_ptr, n_channels, height, width, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = n_channels * height * width
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    rem = offs % (height * width)
    h = rem // width
    w = rem % width
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tril_mask = (h >= w) & mask
    result = tl.where(tril_mask, val, 0.0)
    # isinf: value equals +inf or -inf
    inf = tl.full([1], float('inf'), dtype=tl.float32)
    isinf = (result == inf) | (result == -inf)
    tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_channels, window_size):
        super().__init__()
        self.window_size = window_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_channels = x.shape[0]
        height = x.shape[1]
        width = x.shape[2]
        total = n_channels * height * width
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _tril_isinf_kernel[grid](x, out, n_channels, height, width, BLOCK=BLOCK)
        return out
