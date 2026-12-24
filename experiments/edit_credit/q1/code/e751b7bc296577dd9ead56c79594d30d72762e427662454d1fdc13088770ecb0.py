import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_all_kernel(
    X, Out,
    M, N,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x: (M, N). reduction dim R in {0,1}.
    # out[j] = all over the reduction dim of repeat_interleave(x, R, dim=R).
    # repeat_interleave along the reduced dim does not change which elements
    # are present (only repeats them), so the all-reduction is equivalent to
    # reducing x directly along dim R.
    # torch.all semantics here == "all elements nonzero".
    pid = tl.program_id(0)

    if R == 0:
        # output length N, reduce over M
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.full([BLOCK_N], 1, dtype=tl.int32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            ptr = X + offs_m[:, None] * N + offs_n[None, :]
            x = tl.load(ptr, mask=mask_m[:, None] & mask_n[None, :], other=1.0)
            nz = (x != 0).to(tl.int32)
            acc = acc * tl.min(nz, 0)
        tl.store(Out + offs_n, acc.to(tl.int64), mask=mask_n)
    else:
        # output length M, reduce over N
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        acc = tl.full([BLOCK_M], 1, dtype=tl.int32)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            ptr = X + offs_m[:, None] * N + offs_n[None, :]
            x = tl.load(ptr, mask=mask_m[:, None] & mask_n[None, :], other=1.0)
            nz = (x != 0).to(tl.int32)
            acc = acc * tl.min(nz, 1)
        tl.store(Out + offs_m, acc.to(tl.int64), mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.reduction_dim
        out = torch.empty((N,) if R == 0 else (M,), dtype=torch.bool, device=x.device)

        if R == 0:
            BLOCK_N = 32
            grid = (triton.cdiv(N, BLOCK_N),)
            _repeat_interleave_all_kernel[grid](
                x, out, M, N, R,
                BLOCK_M=32, BLOCK_N=BLOCK_N,
            )
        else:
            BLOCK_M = 32
            grid = (triton.cdiv(M, BLOCK_M),)
            _repeat_interleave_all_kernel[grid](
                x, out, M, N, R,
                BLOCK_M=BLOCK_M, BLOCK_N=32,
            )
        return out
