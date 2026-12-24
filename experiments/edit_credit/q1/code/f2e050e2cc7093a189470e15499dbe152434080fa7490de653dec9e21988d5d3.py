import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, C, R1, C1, RCP, N,
                               TILE: tl.constexpr):
    rprog = tl.program_id(0)
    offs = tl.arange(0, TILE)
    r = rprog * TILE + offs
    r = r.to(tl.int64)
    m = r < N
    c = tl.cdiv(r, C)              # column within the logical matrix (int64)
    r2 = r // C                    # logical row (int64)
    keep = ((c >= R1) | (r2 >= C1) | ((r2 + c) >= RCP)) & m
    x = tl.load(X + r, mask=keep, other=0.0)
    tl.store(OUT + r, x, mask=keep)


def _logical_dims(x):
    nd = x.dim()
    if nd == 0:
        return (1, 1)
    if nd == 1:
        return (x.shape[0], 1)
    return (x.shape[0], x.shape[1])


def _triu_count(R, C, device):
    # exact number of True entries of torch.triu(ones(R, C));
    # shape-dependent only, independent of x values.
    t = torch.ones(R, C, dtype=torch.int8, device=device)
    t = torch.triu(t)
    return int(t.sum().item())


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R, C = _logical_dims(x)
        n = x.numel()
        R1 = R - 1
        C1 = C - 1
        RCP = R + C - 1
        cnt = _triu_count(R, C, x.device)
        out = torch.empty(cnt, dtype=x.dtype, device=x.device)
        flat = x.reshape(-1)
        TILE = 256
        nprog = (n + TILE - 1) // TILE
        _triu_masked_select_kernel[(nprog,)](
            flat, out, C, R1, C1, RCP, n, TILE=TILE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
