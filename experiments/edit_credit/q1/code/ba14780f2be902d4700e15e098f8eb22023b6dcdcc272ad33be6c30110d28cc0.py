import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_tan_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask, other=0)
    y = tl.load(Y + block_off, mask=block_mask, other=0)
    # logical OR on the loaded (bool/i1) values, then promote to float32 for tan
    lor = (x | y).to(tl.float32)
    res = tl.tan(lor)
    tl.store(OUT + block_off, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_or_tan_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
