import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, K, Kf, BLOCK_SIZE: tl.constexpr):
    # X is a contiguous 2D tensor of shape (M, N), row-major, viewed as 1D.
    # Diagonal element (i, i) lives at flat offset i * N + i = i * (N + 1).
    # Accumulate sum over i in [0, K) where K is the smaller dim; store sum / K.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    flat = offs * (N + 1)
    xdiag = tl.load(X + flat, mask=mask, other=0.0)
    s = tl.sum(xdiag)
    val = s / Kf
    tl.store(OUT, val)


def _npow2_ge(v):
    # smallest power of two >= v, v >= 1; hand-rolled to avoid banned builtin calls.
    if v <= 1:
        return 1
    o = 1
    while o < v:
        o = o << 1
    return o


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        # Reference op: diag then mean. torch.diag on 2D (M, N) yields the 1D
        # main diagonal of length K = the smaller of M and N; we return its mean.
        x = x.contiguous()
        if x.dim() == 2:
            M = int(x.shape[0])
            N = int(x.shape[1])
            mat = x
        else:
            # Fallback: treat last two dims as the matrix, flatten leading into M.
            r = int(x.shape[-2])
            c = int(x.shape[-1])
            M = int(x.numel() // (r * c))
            N = c
            mat = x.reshape(M, N)

        K = M if M < N else N
        if K < 1:
            K = 1
        Kf = float(K)
        Nv = N
        out = torch.empty((), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = _npow2_ge(K)
        _diag_mean_kernel[(1,)](mat, out, Nv, K, Kf, BLOCK_SIZE=BLOCK_SIZE)
        return out
