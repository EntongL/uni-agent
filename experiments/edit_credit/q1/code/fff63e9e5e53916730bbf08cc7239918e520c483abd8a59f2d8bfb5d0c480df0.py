import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, K, BLOCK_SIZE: tl.constexpr):
    # Diagonal element (i, i) of row-major (M, N) is at flat index i * (N + 1).
    # Single program loops over the diagonal in tiles, accumulating sum and count.
    acc = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        x = tl.load(X + offs * (N + 1), mask=mask, other=0.0)
        acc += tl.sum(x.to(tl.float32))
        cnt += tl.sum(tl.where(mask, 1.0, 0.0))
    mean = acc / cnt
    tl.store(OUT, mean.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        if x2.dim() == 1:
            M = x2.shape[0]
            N = M
        else:
            M = x2.shape[0]
            N = x2.shape[1]
        K = M if M < N else N

        out = torch.empty((), device=x2.device, dtype=x2.dtype)

        BLOCK_SIZE = 128
        _diag_mean_kernel[(1,)](x2, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
