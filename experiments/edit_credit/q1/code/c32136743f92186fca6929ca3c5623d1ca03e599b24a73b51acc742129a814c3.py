import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    N: tl.constexpr,
    pre: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # out shape [3, 3, 64, 128]; out[s] = src_s + 1, src = [x, t1, t2]
    # source index r = idx % pre ; block s = idx // pre
    # Grid-stride loop: each program advances by num_programs(0) tiles.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        s = offs // pre
        r = offs % pre

        m0 = mask & (s == 0)
        m1 = mask & (s == 1)
        m2 = mask & (s == 2)

        val0 = tl.load(x_ptr + r, mask=m0, other=0.0)
        val1 = tl.load(t1_ptr + r, mask=m1, other=0.0)
        val2 = tl.load(t2_ptr + r, mask=m2, other=0.0)

        val = val0 + val1 + val2 + 1.0
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()

        S = 3
        out_shape = list(x.shape)
        out_shape.insert(dim, S)
        out = torch.zeros(out_shape, dtype=x.dtype, device=x.device)

        N = x.numel()
        pre = N // S

        BLOCK = 1024
        GRID = 256

        _stack_add_kernel[(GRID,)](
            x, t1, t2, out,
            N=N,
            pre=pre,
            GRID=GRID,
            BLOCK=BLOCK,
        )
        return out
