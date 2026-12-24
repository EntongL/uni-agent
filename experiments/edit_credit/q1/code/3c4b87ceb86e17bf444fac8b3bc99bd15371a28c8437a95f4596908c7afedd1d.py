import torch
import triton
import triton.language as tl


@triton.jit
def _add_one_kernel(
    X_ptr,
    OUT_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    # Elementwise x + 1 (the stacked plane that depends on the input).
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elem, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(X_ptr + offs, mask=mask)
        tl.store(OUT_ptr + offs, x + 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        n_elem = x.numel()
        BLOCK = 1024
        grid = (256,)
        x_plus = torch.empty_like(x)
        _add_one_kernel[grid](
            x,
            x_plus,
            n_elem,
            BLOCK=BLOCK,
        )
        x = torch.stack([x_plus, self.tensor1, self.tensor2], dim=self.dim)
        x = torch.add(x, 1)
        return x
