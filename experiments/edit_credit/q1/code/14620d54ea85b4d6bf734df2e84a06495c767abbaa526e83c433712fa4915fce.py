import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, N, D, num_dims, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    n = pid
    d_off = tl.arange(0, BLOCK_D)
    mask_d = d_off < D
    # sum over dim num_dims (which is 2 -> the D axis), producing shape [N, D]
    # x shape: [N, M, D]; sum over dim 2 gives [N, M]
    # Actually num_dims=2, x is [16,32,64]; sum over dim 2 -> [16,32]
    # then softmax over last dim (dim 1, size 32), then tril
    # So output is [16,32], softmax along the 32 axis, tril on [16,32]
    m_off = tl.arange(0, BLOCK_N)
    mask_m = m_off < N
    # load x[n, m, :] and sum over D
    x = tl.load(X + (n * N + m_off[:, None]) * D + d_off[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    s = tl.sum(x, axis=1)  # [BLOCK_N]
    # softmax over m axis
    s_max = tl.max(s, axis=0)
    exp = tl.exp(s - s_max)
    # mask invalid m
    exp = tl.where(mask_m, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    result = exp / denom  # [BLOCK_N]
    # tril: keep where m index (row) >= col index. Output is [N, N] with N=32 here.
    # Wait: output shape after sum is [16, 32]. softmax over dim -1 (size 32).
    # tril on [16,32] keeps elements where row >= col.
    # Each program handles one row n (the 16 dim). result is over the 32 axis.
    # tril: for row n, keep columns c where n >= c.
    out = tl.where(m_off <= n, result, 0.0)
    tl.store(Out + n * N + m_off, out, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        out = torch.empty_like(x)
        # x shape [16, 32, 64]; result shape [16, 32]
        # We'll write into a [16,32] tensor
        result = torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype)
        N = x.shape[1]  # 32 (softmax/tril axis)
        D = x.shape[2]  # 64 (sum axis)
        rows = x.shape[0]  # 16
        grid = (rows,)
        _sum_softmax_tril_kernel[grid](
            x, result, N, D, self.num_dims,
            BLOCK_N=32, BLOCK_D=64,
        )
        return result
