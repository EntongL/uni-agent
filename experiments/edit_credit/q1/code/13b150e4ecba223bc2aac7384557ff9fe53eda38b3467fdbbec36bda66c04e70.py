import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_exp_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # Softmax over dim 1, then exp.  out[i,j] = exp( exp(x[i,j]) / sum_k exp(x[i,k]) )
    #
    # Fixed grid of 256 programs; each program covers one row, looping rows in
    # strides of 256.  Rows are masked by col (N < BLOCK_N generally), so this is
    # general for any N without runtime block-size selection.
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    NEG_INF = float("-inf")
    pid0 = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for r in tl.range(pid0, M, nprogs):
        base = x_ptr + r * N
        x = tl.load(base + cols, mask=col_mask, other=NEG_INF).to(tl.float32)
        ex = tl.exp(x)                              # e^x  (masked lanes -> 0.0)
        denom = tl.sum(tl.where(col_mask, ex, 0.0), 0)  # Z = sum_j e^{x_j}
        sm = tl.where(col_mask, ex / denom, 0.0)    # softmax(x)
        out = tl.exp(sm)                            # exp(softmax(x))
        tl.store(out_ptr + r * N + cols, out.to(out_ptr.dtype.element_ty), mask=col_mask)


# Fixed compile-time tile width; col_mask (cols < N) keeps any N safe.
BLOCK_N = 64


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        M, N = source.shape
        output = torch.empty_like(source)
        softmax_exp_kernel[(256,)](source, output, M, N, BLOCK_N=BLOCK_N)
        return output
