import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(x_ptr, out_ptr, dim1, dim2, n,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for base in range(pid, n, tl.num_programs(0)):
        r = base % dim2
        q = base // dim2
        c = base % dim1
        p = base // dim1

        r_idx = dim2 - 1 - r
        c_idx = dim1 - 1 - c
        src = ((p * dim1 + c_idx) * dim2 + r_idx)

        v = tl.load(x_ptr + src)
        keep = r_idx >= c_idx
        v = tl.where(keep, v, 0.0)
        tl.store(out_ptr + base, v)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        shape = list(x.shape)
        out = torch.empty_like(x)
        n = 1
        for s in shape:
            n *= s
        grid = (256,)
        _flip_triu_kernel[grid](x, out, dim1, dim2, n, BLOCK=1)
        return out
