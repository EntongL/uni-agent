import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, total, n, stride, BLOCK_SIZE: tl.constexpr):
    # x is the input tensor after dropping every size-1 dimension.
    #   - square  (R == C == n): out[i] = x[i, i]  -> source index i * (n + 1)
    #   - 1-D    (R or C == 1): out[i] = x[i]      -> source index i * 1
    # A single kernel handles both by passing stride = n + 1 or 1.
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
        if len(kept) == 2 and kept[0] == kept[1]:
            # real squeeze+diag case: squeezed is a square n x n matrix
            n = kept[0]
            stride = n + 1
        elif len(kept) == 1:
            # 1-D fallback: diag of a 1-D tensor is the identity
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
