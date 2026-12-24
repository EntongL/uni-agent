import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, M, N, NUM_DIMS, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    if NUM_DIMS == 0:
        x = tl.load(X + offs_m[:, None] * M * N + offs_n[None, :] * N,
                    mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        s = tl.sum(x, axis=0)
        e = tl.exp(s - tl.max(s))
        out = e / tl.sum(e)
        out = tl.where(offs_m[:, None] <= offs_n[None, :], out, 0.0)
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
                 mask=mask_m[:, None] & mask_n[None, :])
    else:
        x = tl.load(X + offs_m[:, None] * M * N + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        s = tl.sum(x, axis=1)
        e = tl.exp(s - tl.max(s))
        out = e / tl.sum(e)
        out = tl.where(offs_m[:, None] >= offs_n[None, :], out, 0.0)
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
                 mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        if self.num_dims == 0:
            M, N = x.shape[1], x.shape[2]
        else:
            M, N = x.shape[0], x.shape[2]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _sum_softmax_tril_kernel[(1,)](
            x, out, M, N, self.num_dims,
            BLOCK_M=triton.next_power_of_2(M),
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
