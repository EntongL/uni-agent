import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_kernel(X, OUT,
                         M, N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * N
    # Load the full row of N elements (N is small here).
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(x_base + offs_n, mask=mask_n, other=float('-inf'))
    # Softmax along dim=1 (columns).
    x_max = tl.max(x, 0)
    # Guard against all -inf rows (shouldn't happen with real data).
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    exp_x = tl.exp(x - x_max)
    # Masked-out positions (offs_n >= N) contribute 0 to sum since exp(-inf)=0.
    sum_exp = tl.sum(exp_x, 0)
    softmax = exp_x / sum_exp
    # Lower triangular mask: keep where col <= row.
    tril_mask = (offs_n <= row) & mask_n
    out = tl.where(tril_mask, softmax, 0.0)
    out_base = OUT + row * N
    tl.store(out_base + offs_n, out, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_tril_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
