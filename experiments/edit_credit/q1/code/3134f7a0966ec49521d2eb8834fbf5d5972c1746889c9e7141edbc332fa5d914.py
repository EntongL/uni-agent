import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, K, Kf, BLOCK_SIZE: tl.constexpr):
    # X is a contiguous 2D tensor of shape (M, N), row-major, viewed as 1D.
    # Diagonal element (i, i) lives at flat offset i * N + i = i * (N + 1).
    # Accumulate sum over i in [0, K) where K = min(M, N); store sum / K.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    flat = offs * (N + 1)
    xdiag = tl.load(X + flat, mask=mask, other=0.0)
    s = tl.sum(xdiag)
    val = s / Kf
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        # Reference: x = torch.diag(x); x = torch.mean(x); return x
        # torch.diag on a 2D (M, N) tensor -> 1D of length K=min(M,N); mean over it.
        x = x.contiguous()
        if x.dim() == 2:
            M = x.shape[0]
            N = x.shape[1]
            mat = x
        else:
            # Fallback: treat last two dims as the matrix, flatten leading into M.
            r = x.shape[-2]
            c = x.shape[-1]
            M = int(x.numel() // (r * c))
            N = c
            mat = x.reshape(M, N)

        K = min(M, N)
        Kf = float(K) if K > 0 else 1.0
        Nv = int(N)
        out = torch.empty((), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(max(1, K))
        _diag_mean_kernel[(1,)](mat, out, Nv, K, Kf, BLOCK_SIZE=BLOCK_SIZE)
        return out
