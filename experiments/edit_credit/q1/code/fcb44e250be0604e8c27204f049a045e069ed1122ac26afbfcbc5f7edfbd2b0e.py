import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_sigmoid_kernel(x_ptr, out_ptr, num_inputs, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_inputs

    offs = tl.arange(0, BLOCK)
    mask = offs < num_inputs
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))

    # Iteratively extract the max k times -> yields top-k in descending order,
    # matching torch.topk(x, k) default (sorted=True, largest=True).
    for i in range(0, k):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        s = tl.sigmoid(m)
        tl.store(out_ptr + row * k + i, s)
        vals = tl.where(offs == idx, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, num_inputs, k):
        super().__init__()
        self.k = k
        self.num_inputs = num_inputs

    def forward(self, x):
        out = torch.empty((x.shape[0], self.k), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (x.shape[0],)
        _topk_sigmoid_kernel[grid](x, out, self.num_inputs, self.k, BLOCK=BLOCK)
        return out
