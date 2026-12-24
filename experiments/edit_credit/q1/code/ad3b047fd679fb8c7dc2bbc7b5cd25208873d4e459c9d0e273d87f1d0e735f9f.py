import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, D,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    # x: [N, D, D] (input), sum over dim=2 -> [N, D]
    # softmax over last dim (D), then tril
    row = tl.program_id(0)
    # Sum over dim=2 for this row of the [N, D] result
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d_off = d0 + tl.arange(0, BLOCK_D)
        mask = d_off < D
        vals = tl.load(x_ptr + (row * D + d_off) * D, mask=mask, other=0.0)
        # sum over the innermost dim (D)
        # x[row, d_off, :] -> shape [BLOCK_D, D]
        s = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k0 in range(0, D, BLOCK_D):
            k_off = k0 + tl.arange(0, BLOCK_D)
            kmask = k_off < D
            block = tl.load(
                x_ptr + ((row * D + d_off[:, None]) * D + k_off[None, :]),
                mask=mask[:, None] & kmask[None, :], other=0.0,
            )
            s += tl.sum(block, axis=1)
        acc += s
    # softmax over D
    m = tl.max(acc, axis=0)
    e = tl.exp(acc - m)
    denom = tl.sum(e, axis=0)
    result = e / denom
    # tril: zero out where col > row
    col = tl.arange(0, BLOCK_D)
    result = tl.where(col <= row, result, 0.0)
    tl.store(out_ptr + row * D + col, result, mask=col < D)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        D = shape[1]
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        BLOCK_D = 64
        grid = (N,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, D,
            BLOCK_N=1, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out
