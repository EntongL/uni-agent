import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, OUT, MINV, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # Reference is torch.acos(x); libdevice acospf is the IEEE-acos source
    # CUDA/npu backends use for torch.acos, so this matches to ~1e-6 rel (no
    # trig-free branch to misclassify). Domain [-1,1] is guaranteed by the
    # generator (torch.clamp(x,-1,1)); no NaN path.
    y = tl.extra.libdevice.acos(x)
    y = tl.maximum(y, MINV)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        x_contig = x.contiguous()
        total = x_contig.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x_contig, out, float(self.min_value), total, BLOCK_SIZE=BLOCK_SIZE)
        return out
