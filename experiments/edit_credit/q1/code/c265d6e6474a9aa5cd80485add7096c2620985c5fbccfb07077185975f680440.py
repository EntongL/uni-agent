import torch
import triton
import triton.language as tl


@triton.jit
def _noop_probe(Xp, Op, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < numel
    x = tl.load(Xp + offs, mask=m)
    tl.store(Op + offs, x, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(numel, 1024),)
        _noop_probe[grid](x, out, numel, BLOCK_SIZE=1024)
        return out
