import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(X, Values, Out,
                          N, M, K,
                          IS_FLOAT: tl.constexpr,
                          EPS: tl.constexpr,
                          BLOCK_N: tl.constexpr,
                          BLOCK_M: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    # Reference: grid_x, _ = torch.meshgrid(x, y)  ->  grid_x has shape (N, M)
    # (default indexing='ij'):  grid_x[i, j] = x[i].
    # out[i, j] = True if x[i] is "in" values else False.  out dtype is bool.
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    n_mask = rn < N
    m_mask = rm < M

    xv = tl.load(X + rn, mask=n_mask, other=0)  # (BLOCK_N,)

    # Membership over the (possibly large) values set, computed once per x[i].
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_mask = rk < K
        vv = tl.load(Values + rk, mask=k_mask, other=0)  # (BLOCK_K,)
        if IS_FLOAT:
            match = tl.abs(xv[:, None] - vv[None, :]) < EPS
        else:
            match = xv[:, None] == vv[None, :]
        match = tl.where(k_mask[None, :], match, False)
        acc += tl.max(match.to(tl.int32), axis=1)

    flag = (acc > 0)  # (BLOCK_N,) boolean: does x[i] appear in values?
    out = tl.broadcast_to(flag[:, None], (BLOCK_N, BLOCK_M))
    mask = n_mask[:, None] & m_mask[None, :]
    tl.store(Out + rn[:, None] * M + rm[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        M = y.shape[0]
        K = values.shape[0]
        out = torch.empty((N, M), dtype=torch.bool, device=x.device)

        is_float = x.is_floating_point()
        eps = 1e-5 if is_float else 0.0

        BLOCK_N = 16
        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _meshgrid_isin_kernel[grid](x, values, out, N, M, K,
                                    IS_FLOAT=is_float, EPS=eps,
                                    BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out


if __name__ == "__main__":
    x = torch.tensor([1, 2, 3])
    y = torch.tensor([4, 5, 6])
    values = torch.tensor([2, 3, 4])
    m = ModelNew()
    got = m(x, y, values)
    print("got:", got, got.dtype)
    print("shape:", got.shape)
    print("expect rows:", [[0, 0, 0], [1, 1, 1], [1, 1, 1]])
