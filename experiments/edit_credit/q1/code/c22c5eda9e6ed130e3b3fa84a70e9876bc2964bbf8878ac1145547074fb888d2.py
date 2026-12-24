import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_floor_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # sigmoid via exp; use float32 accumulation for stability
    xf = x.to(tl.float32)
    exp_neg = tl.exp(-xf)
    sig = 1.0 / (1.0 + exp_neg)
    fl = tl.floor(sig)
    res = fl.to(Y.dtype.element_ty)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_floor_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
