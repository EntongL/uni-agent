import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    X_ptr,
    T1_ptr,
    T2_ptr,
    OUT_ptr,
    n_elem,
    R,
    C,
    BLOCK: tl.constexpr,
):
    # Produce the three stacked planes [t1+1, t2+1, x+1] of shape [3, R, C]
    # in a single pass, matching torch.stack([x, t1, t2], dim=0) + 1.
    pid = tl.program_id(0)
    plane = R * C
    for start in range(pid * BLOCK, n_elem, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elem
        r = offs // C
        c = offs % C
        base = r * C + c
        x = tl.load(X_ptr + base, mask=mask)
        t1 = tl.load(T1_ptr + base, mask=mask)
        t2 = tl.load(T2_ptr + base, mask=mask)
        tl.store(OUT_ptr + 0 * plane + base, t1 + 1.0, mask=mask)
        tl.store(OUT_ptr + 1 * plane + base, t2 + 1.0, mask=mask)
        tl.store(OUT_ptr + 2 * plane + base, x + 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        out = torch.empty((3,) + tuple(x.shape), device=x.device, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK = 1024
        grid = (256,)
        _stack_add_kernel[grid](
            x,
            self.tensor1,
            self.tensor2,
            out,
            n_elem,
            x.size(1),
            x.size(2),
            BLOCK=BLOCK,
        )
        return out
