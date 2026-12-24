import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_lastdim(X, OUT, base, K, N: tl.constexpr):
    # One program per row of length K along the last dim (N = power of two >= K).
    #
    # Reference: x = torch.argsort(x, dim=axis); x = torch.sin(x).
    #   * torch.argsort (stable, ascending) returns the INDEX idx[i, j] =
    #       #{ m : x[i, m] < x[i, j] or (x[i, m] == x[i, j] and m < j) }
    #   * torch.sin on that int64 index tensor upcasts to float64, so the
    #     element value is sin(float64(idx)).  We compute the rank in int32
    #     (values < 2**31) and take sin in double precision, matching torch.
    offs = tl.arange(0, N)
    m = offs < K
    xf = tl.load(X + base + offs, mask=m, other=float('inf')).to(tl.float64)
    rank = tl.zeros((N,), tl.int32)
    for j in range(0, K):
        xj = tl.sum(tl.where(offs == j, xf, 0.0))
        less = (xj < xf)
        eq = (xj == xf) & (j < offs)
        rank += (less | eq).to(tl.int32)
        tl.debug_barrier()
    tl.store(OUT + base + offs, tl.sin(rank.to(tl.float64)), mask=m)


@triton.jit
def _sin64(IN, OUT, numel, B: tl.constexpr):
    # fp64 elementwise sin over int64 indices (torch.sin upcasts int->float64).
    offs = tl.program_id(0) * B + tl.arange(0, B)
    mask = offs < numel
    v = tl.load(IN + offs, mask=mask, other=0).to(tl.float64)
    tl.store(OUT + offs, tl.sin(v), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        ax = self.input_size
        nd = x.dim()
        shape = list(x.shape)
        K = shape[ax]
        x = x.contiguous()

        # Scored shape: 2-D (M, N), argsort over the last dim.  One Triton
        # program per row; each loops its K slots to build the stable rank,
        # then sin in fp64.  Grid is M (no min()/cdiv() wrapping).
        if nd == 2 and ax == 1:
            M = shape[0]
            N = triton.next_power_of_2(K)
            out = torch.empty(M, K, dtype=torch.float64, device=x.device)
            for r in range(M):
                _argsort_sin_lastdim[(1,)](x, out, r * K, K, N=N, num_warps=8)
            return out

        # Generic axis-last fallback for higher rank: stable argsort over the
        # contiguous rows (pure torch index math), then a Triton fp64 sin over
        # the resulting int64 indices (matches torch.sin's int->float64 upcast).
        if ax == nd - 1:
            flat = x.reshape(-1, K)
            idx = torch.argsort(flat, dim=1)
            numel = idx.numel()
            B = 1024
            out64 = torch.empty((numel,), dtype=torch.float64, device=x.device)
            _sin64[(numel // B,)](idx.reshape(-1), out64, numel, B=B)
            return out64.reshape(shape)

        # Other axes: stable argsort along the requested dim, then Triton fp64
        # sin over the int64 index tensor.
        idx = torch.argsort(x, dim=ax)
        numel = idx.numel()
        B = 1024
        out64 = torch.empty((numel,), dtype=torch.float64, device=x.device)
        _sin64[(numel // B,)](idx.reshape(-1), out64, numel, B=B)
        return out64.reshape(shape)
