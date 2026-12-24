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
    S: tl.constexpr,
    pre: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # N = numel of each source tensor (== S * pre)
    # pre = number of elements in one output block (contiguous)
    # Output layout: [S, S, *rest]
    #   block s (s in 0..S-1) occupies output indices [s*pre, (s+1)*pre)
    #   block 0 <- x, block 1 <- t1, block 2 <- t2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for start in range(pid, N, nprog):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N

        s = offs // pre
        r = offs % pre

        x_val = tl.load(x_ptr + r, mask=mask, other=0.0)
        t1_val = tl.load(t1_ptr + r, mask=mask, other=0.0)
        t2_val = tl.load(t2_ptr + r, mask=mask, other=0.0)

        val = tl.where(s == 0, x_val, tl.where(s == 1, t1_val, t2_val))
        val = val + 1.0

        out_idx = s * pre + r
        tl.store(out_ptr + out_idx, val, mask=mask)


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
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        N = x.numel()
        # pre = elements per output block = N // S
        pre = N // S

        BLOCK = 1024
        grid = (256,)

        _stack_add_kernel[grid](
            x, t1, t2, out,
            N=N,
            S=S,
            pre=pre,
            BLOCK=BLOCK,
        )
        return out
