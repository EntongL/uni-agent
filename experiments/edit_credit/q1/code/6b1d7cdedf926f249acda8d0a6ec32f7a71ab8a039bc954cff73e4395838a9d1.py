import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    X_ptr,
    T1_ptr,
    T2_ptr,
    OUT0_ptr,
    OUT1_ptr,
    OUT2_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    # Emulate torch.stack([x, t1, t2], dim=0) + 1, split into the three planes.
    # Plane 0 = t1 + 1, plane 1 = t2 + 1, plane 2 = x + 1.
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elem, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(X_ptr + offs, mask=mask)
        t1 = tl.load(T1_ptr + offs, mask=mask)
        t2 = tl.load(T2_ptr + offs, mask=mask)
        tl.store(OUT0_ptr + offs, t1 + 1.0, mask=mask)
        tl.store(OUT1_ptr + offs, t2 + 1.0, mask=mask)
        tl.store(OUT2_ptr + offs, x + 1.0, mask=mask)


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
        out0 = torch.empty_like(self.tensor1)
        out1 = torch.empty_like(self.tensor2)
        out2 = torch.empty_like(x)
        _stack_add_kernel[grid](
            x,
            self.tensor1,
            self.tensor2,
            out0,
            out1,
            out2,
            n_elem,
            BLOCK=BLOCK,
        )
        return [out0, out1, out2]
