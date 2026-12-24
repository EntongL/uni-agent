import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr,
                        stride_xm, stride_om,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * stride_xm

    offs = tl.arange(0, BLOCK_SIZE)
    val = tl.load(x_ptr + base + offs)

    # stable ascending argsort (ties resolved by lower index first)
    for i in range(0, BLOCK_SIZE):
        v_i = tl.sum(tl.where(offs == i, val, float('-inf')))
        tie_i = tl.sum(tl.where(offs == i, offs, 0))
        rank = tl.sum(tl.where((val < v_i) | ((val == v_i) & (offs < tie_i)), 1, 0))
        tl.store(out_ptr + base + rank, tl.sin(tl.cast(rank, tl.float64)).to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.int64)
        M, N = x.shape
        grid = (M,)
        _argsort_sin_kernel[grid](x, out, x.stride(0), out.stride(0), M, N,
                                  BLOCK_SIZE=triton.next_power_of_2(N))
        return out
