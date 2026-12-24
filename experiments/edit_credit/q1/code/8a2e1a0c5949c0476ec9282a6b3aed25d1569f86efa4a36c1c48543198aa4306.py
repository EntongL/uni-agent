import torch
import triton
import triton.language as tl


@triton.jit
def _cos_min_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    cx = tl.cos(x)
    res = tl.minimum(cx, y)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        out = torch.empty_like(input1)
        n_elements = input1.numel()
        BLOCK_SIZE = 512
        # flatten views; tensors are contiguous in these workloads
        x_f = input1.reshape(-1)
        y_f = input2.reshape(-1)
        out_f = out.reshape(-1)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_min_kernel[grid](x_f, y_f, out_f, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
