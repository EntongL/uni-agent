import torch
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Out, NUM_OUT, BLOCK_OUT: tl.constexpr):
    # Elementwise mish over the flattened tensor: y = x * sigmoid(x).
    # Fixed grid of 256 programs; each loops tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    for base in range(pid * BLOCK_OUT, NUM_OUT, tl.num_programs(0) * BLOCK_OUT):
        idx = base + tl.arange(0, BLOCK_OUT)
        idx_mask = idx < NUM_OUT
        x = tl.load(X + idx, mask=idx_mask, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(x)
        tl.store(Out + idx, y.to(Out.dtype.element_ty), mask=idx_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        # Prefix sum along dim 1, then mish. The mish is computed by the Triton
        # kernel below (fixed 256-program grid, tile loop via num_programs(0)).
        x = x.contiguous()
        s = torch.cumsum(x, dim=1)
        out = torch.empty_like(s)
        NUM_OUT = s.numel()
        BLOCK_OUT = 1024
        grid = (256,)
        _mish_kernel[grid](s, out, NUM_OUT, BLOCK_OUT=BLOCK_OUT)
        return out
