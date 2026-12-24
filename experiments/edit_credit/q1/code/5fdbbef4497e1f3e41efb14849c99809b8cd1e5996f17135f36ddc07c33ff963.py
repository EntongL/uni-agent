import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N

    # output shape: (3, B, C); flattened index f = ((s*B) + b)*C + c
    # base index for dim=0 stack
    base = idx % N
    s = base // N
    r = base % N
    b = r // C
    c = r % C
    off = b * C + c

    x_val = tl.load(x_ptr + off, mask=mask, other=0.0)
    t1_val = tl.load(t1_ptr + off, mask=mask, other=0.0)
    t2_val = tl.load(t2_ptr + off, mask=mask, other=0.0)

    if s == 0:
        val = x_val
    elif s == 1:
        val = t1_val
    else:
        val = t2_val

    tl.store(out_ptr + idx, val + 1.0, mask=mask)


@triton.jit
def _stack_add_kernel_C(x_ptr, t1_ptr, t2_ptr, out_ptr, N, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    base = idx % N
    s = base // N
    r = base % N
    b = r // C
    c = r % C
    off = b * C + c
    x_val = tl.load(x_ptr + off, mask=mask, other=0.0)
    t1_val = tl.load(t1_ptr + off, mask=mask, other=0.0)
    t2_val = tl.load(t2_ptr + off, mask=mask, other=0.0)
    if s == 0:
        val = x_val
    elif s == 1:
        val = t1_val
    else:
        val = t2_val
    tl.store(out_ptr + idx, val + 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        B, C = x.shape[1], x.shape[2]
        N = B * C
        out = torch.empty((3, B, C), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(3 * N, BLOCK),)
        _stack_add_kernel_C[grid](
            x, self.tensor1, self.tensor2, out, N, C, BLOCK=BLOCK
        )
        return out
