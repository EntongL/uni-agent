import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))

    # torch.median for even N returns the lower middle element (index N//2 - 1, 0-indexed)
    # i.e., the (N//2)-th smallest element using 1-based ranking, which is index N//2-1 in 0-based.

    # Compute less and eq for all elements to find rank
    x_col = tl.reshape(x, (1, BLOCK_N))  # (1, N)
    x_row = tl.reshape(x, (BLOCK_N, 1))  # (N, 1)
    less = tl.sum(tl.where(x_row < x_col, 1, 0), axis=1)  # (N,)
    eq = tl.sum(tl.where(x_row == x_col, 1, 0), axis=1)   # (N,)

    # For even N, torch.median returns element at sorted position N//2 - 1 (0-indexed)
    k = N // 2 - 1  # 63 for N=128

    mask = (less <= k) & (k < less + eq)
    val = tl.sum(tl.where(mask, x, 0))

    result = tl.math.tanh(val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
