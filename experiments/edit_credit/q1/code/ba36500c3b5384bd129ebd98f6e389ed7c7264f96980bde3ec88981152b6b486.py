import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_inner, n_dim,
                   BLOCK: tl.constexpr):
    # One program computes one output element. pid indexes the flattened
    # (outer, inner, dim) tensor; the element's cumsum index is pid % n_dim and
    # its row base is (pid // n_dim) * n_dim * n_inner.
    pid = tl.program_id(0)
    k = pid % n_dim
    base = (pid // n_dim) * n_dim * n_inner

    offs = tl.arange(0, BLOCK)
    x = tl.load(X + base + offs * n_inner, mask=offs < n_dim, other=0.0).to(tl.float32)

    # out[k] = sum_{j<=k} x[j] - 1
    val = tl.sum(tl.where(offs <= k, x, 0.0), axis=0)
    tl.store(OUT + base + k * n_inner, (val - 1.0).to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dim = self.dim % nd
        n_inner = int(x.shape[dim + 1:].numel()) if dim + 1 < nd else 1
        n_dim = int(x.shape[dim])
        out = torch.empty_like(x, dtype=self.dtype)

        numel = x.numel()
        if numel == 0:
            return out

        xf = x.reshape(numel).contiguous()
        of = out.reshape(numel)

        grid = (numel,)
        block = triton.next_power_of_2(max(n_dim, 1))
        _cumsum_kernel[grid](xf, of, n_inner, n_dim, BLOCK=block)
        return out
