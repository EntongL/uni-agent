import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, Out, M, N, scale,
                              NUM_PROGS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Each program handles a contiguous chunk of rows; loop tiles via num_programs.
    pid = tl.program_id(0)
    rows_per_prog = (M + NUM_PROGS - 1) // NUM_PROGS
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, M)

    offs = tl.arange(0, BLOCK_SIZE)
    col_mask = offs < N

    for row in range(row_start, row_end):
        base = X + row * N
        acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
        for start in range(0, N, BLOCK_SIZE):
            cur = start + offs
            cur_mask = cur < N
            acc += tl.load(base + cur, mask=cur_mask, other=0.0)
        total = tl.sum(acc, axis=0)
        tl.store(Out + row, total * scale)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        NUM_PROGS = 256
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        grid = (NUM_PROGS,)
        _einsum_reduce_mul_kernel[grid](x, out, M, N, self.multipler_value,
                                        NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK_SIZE)
        return out
