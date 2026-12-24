import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(X, Out,
                    M, N,
                    BLOCK_M: tl.constexpr,
                    N_MINUS_1):
    # Each program handles one column j. Reduce over rows (dim 0).
    pid_j = tl.program_id(0)
    if pid_j >= N:
        return

    j = pid_j
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    base = X + offs_m * N + j
    x = tl.load(base, mask=mask_m, other=0.0)

    # mean over rows
    x_sum = tl.sum(x, axis=0)
    mean = x_sum / M

    # unbiased variance: sum((x-mean)^2) / (M-1)
    diff = tl.where(mask_m, x - mean, 0.0)
    sq = diff * diff
    ss = tl.sum(sq, axis=0)
    var = ss / N_MINUS_1
    std = tl.sqrt(var)

    # divide column by std
    res = x / std
    tl.store(Out + offs_m * N + j, res, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)

        BLOCK_M = triton.next_power_of_2(max(1, M))
        # denominator: unbiased -> M-1, biased -> M
        if self.unbiased:
            denom = M - 1
        else:
            denom = M
        denom = max(1, denom)

        grid = (N,)
        _std_div_kernel[grid](x, out, M, N,
                              BLOCK_M=BLOCK_M,
                              N_MINUS_1=float(denom))
        return out
