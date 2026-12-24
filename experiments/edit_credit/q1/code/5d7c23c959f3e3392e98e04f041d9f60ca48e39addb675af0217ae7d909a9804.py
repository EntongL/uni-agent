import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_split_kernel(x_ptr, o0_ptr, o1_ptr, n, split,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.log(1.0 + tl.exp(x))
        m0 = (offs < split) & mask
        tl.store(o0_ptr + offs, y, mask=m0)
        m1 = (offs >= split) & mask
        tl.store(o1_ptr + (offs - split), y, mask=m1)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.n_classes = n_classes
        self.split_sizes = list(split_sizes)

    def forward(self, x):
        bsz = x.shape[0]
        s0 = self.split_sizes[0]
        s1 = self.split_sizes[1]
        o0 = torch.empty((bsz, s0), dtype=x.dtype, device=x.device)
        o1 = torch.empty((bsz, s1), dtype=x.dtype, device=x.device)
        n = x.numel()
        grid = (256,)
        _softplus_split_kernel[grid](x, o0, o1, n, s0, BLOCK=1024)
        out = torch.stack((o0, o1), dim=0)
        return out[0], out[1]
