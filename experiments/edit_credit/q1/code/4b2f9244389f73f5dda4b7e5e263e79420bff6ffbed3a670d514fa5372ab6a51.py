import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # sum over dim 2 (size N) of x[M, K, N]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k = 0
    while k < N:
        offs_k = k + tl.arange(0, BLOCK_N)
        kmask = offs_k < N
        x = tl.load(x_ptr + (offs_m[:, None] * N + offs_k[None, :]),
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        acc += x
        k += BLOCK_N

    # softmax over dim -1 (N)
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    # tril: keep where m >= n
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    result = tl.where(tril_mask & mask, result, 0.0)

    out = out_ptr + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (M // BLOCK_M, N // BLOCK_N)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out.reshape(shape[:-1])
