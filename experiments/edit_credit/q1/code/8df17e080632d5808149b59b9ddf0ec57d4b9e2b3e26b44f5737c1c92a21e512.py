import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x has shape (N, M, K). sum over dim K -> (N, M).
    # softmax over last dim (M), then tril over (N, M).
    n = tl.program_id(0)
    # accumulate sum over K for each m
    m = tl.arange(0, M)
    k = tl.arange(0, BLOCK_K)
    total = tl.zeros((M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + k
        mask = ks < K
        vals = tl.load(x_ptr + (n * M + m)[None, :] * K + ks[:, None],
                       mask=mask[:, None], other=0.0)
        total += tl.sum(vals, axis=0)
    # softmax over M
    max_val = tl.max(total, axis=0)
    exp = tl.exp(total - max_val)
    denom = tl.sum(exp, axis=0)
    sm = exp / denom
    # tril: keep where m <= n
    out_mask = m <= n
    out = tl.where(out_mask, sm, 0.0)
    tl.store(out_ptr + n * M + m, out, mask=(m < M))


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[-1]
        M = shape[-2]
        N = shape[0]
        out = torch.empty((N, M), dtype=torch.float32, device=x.device)
        BLOCK_K = 64
        grid = (N,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, M, K, BLOCK_K,
        )
        return out
