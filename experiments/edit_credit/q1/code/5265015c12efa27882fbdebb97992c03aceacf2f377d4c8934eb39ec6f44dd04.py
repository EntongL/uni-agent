import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(x_ptr + offsets, mask=mask)
    yv = tl.load(y_ptr + offsets, mask=mask)
    eq = (xv == yv).to(tl.float32)
    res = tl.minimum(tl.maximum(eq, 0.0), 1.0)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _eq_clamp_kernel[(total_blocks,)](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
