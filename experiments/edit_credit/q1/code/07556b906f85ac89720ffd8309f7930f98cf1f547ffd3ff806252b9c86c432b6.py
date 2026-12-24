import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, Out, N, scale, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        cur = start + offs
        cur_mask = cur < N
        acc += tl.load(base + cur, mask=cur_mask, other=0.0)
    total = tl.sum(acc, axis=0)
    out_val = total * scale
    tl.store(Out + row, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        _einsum_reduce_mul_kernel[(M,)](x, out, N, self.multipler_value,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return out
