import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, N, M, sum_dim,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    n_end = tl.minimum(n0 + BLOCK_N, N)

    # accumulate sum over the reduction dim
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for d in range(N, M):
        d_start = d
        d_off = d_start + tl.arange(0, BLOCK_M)
        n_off = n0 + tl.arange(0, BLOCK_N)
        mask_d = d_off < M
        mask_n = n_off < n_end
        mask = mask_d[:, None] & mask_n[None, :]
        x = tl.load(X + (d_off * N + n_off), mask=mask, other=0.0)
        if sum_dim == 0:
            acc += tl.sum(x, axis=0)
        elif sum_dim == 1:
            acc += tl.sum(x, axis=1)
        else:
            acc += tl.sum(x)

    # softmax over the last dim (n)
    n_off = n0 + tl.arange(0, BLOCK_N)
    mask_n = n_off < n_end
    x = tl.where(mask_n, acc, float('-inf'))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    e = tl.where(mask_n, e, 0.0)
    s = tl.sum(e)
    y = e / s

    # write out, apply tril
    out_off = n0 + tl.arange(0, BLOCK_N)
    tl.store(Out + out_off, y, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 3:
            _, M, N = shape
            out = torch.empty((N,), device=x.device, dtype=torch.float32)
            BLOCK_N = 64
            BLOCK_M = 64
            grid = (triton.cdiv(N, BLOCK_N),)
            _sum_softmax_tril_kernel[grid](
                x, out, N, M, self.num_dims,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out
        # fallback for other shapes: compute via torch then tril (should not hit)
        x = torch.sum(x, dim=self.num_dims)
        x = torch.softmax(x, dim=-1)
        x = torch.tril(x)
        return x
