import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT,
                               N, M,
                               BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0)
    i = base // M          # flattened row of the MxM logical matrix
    j0 = base % M          # flattened col start (tile of size M)
    offs = tl.arange(0, BLOCK_SIZE)
    sel = offs < M
    x = tl.load(X + base * M + offs, mask=sel, other=0.0)
    keep = (j0 + offs) >= i
    tl.store(OUT + base * M + offs, x, mask=keep & sel)


def _logical_dim(x):
    n = x.reshape(-1).numel()
    d = int(torch.tensor([n]).sqrt().item())
    if d * d != n:
        raise ValueError("triu_masked_select requires a perfect-square element count")
    return d


def _count_triu(d):
    # number of (i,j) with j >= i over a flattened d*d matrix, j < M (M = d*d)
    # == number of True entries in torch.triu(torch.ones(M, M))
    M = d * d
    return M * (M + 1) // 2


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        n = flat.numel()
        d = _logical_dim(x)
        M = d * d
        cnt = _count_triu(d)
        out = torch.empty(cnt, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(M)
        grid = (n // M,)
        _triu_masked_select_kernel[grid](flat, out, N=n, M=M, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
