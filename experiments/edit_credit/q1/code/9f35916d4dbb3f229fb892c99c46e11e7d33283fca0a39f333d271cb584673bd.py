import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, total, n, stride, BLOCK_SIZE: tl.constexpr):
    # total = number of elements of the (squeezed) input tensor
    # n     = number of diagonal elements to write
    # stride = (n + 1) for a square n x n tensor (diagonal gather), or 1 for a
    #          1-D tensor (identity).  Fixed 256-program grid looping tiles.
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for i in tl.range(start, total, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        val = tl.load(x_ptr + offs * stride, mask=mask)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kept = [s for s in x.shape if s != 1]
        if len(kept) == 2:
            r, c = kept
            if r == c:
                n = r
                stride = n + 1
            else:
                n = max(r, c)
                stride = 1
        elif len(kept) == 1:
            n = kept[0]
            stride = 1
        else:
            n = 1
            stride = 1
        total = x.numel()
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 32
        _diag_kernel[(256,)](x, out, total, n, stride, BLOCK_SIZE=BLOCK_SIZE)
        return out
