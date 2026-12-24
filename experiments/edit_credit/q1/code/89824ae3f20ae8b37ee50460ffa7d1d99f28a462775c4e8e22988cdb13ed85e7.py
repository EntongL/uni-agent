import torch
import triton
import triton.language as tl


@triton.jit
def _diag_masked_select_kernel(X, OUT, C, R1, C1, RCP, N,
                               TILE: tl.constexpr):
    # DIAGNOSTIC: identical structure to the proven 256-program contiguous kernel
    # (TILE=64, contiguous r=rprog*TILE+offs, r%C / r//C). OUT is pre-seeded to -1e9
    # on the host; masked slots keep -1e9 so any unmasked-slot leakage shows up as a
    # giant error at a NON-diagonal (golden != -1e9) index.
    rprog = tl.program_id(0)
    offs = tl.arange(0, TILE)
    r = rprog * TILE + offs
    m = r < N
    c = r % C
    i = r // C
    keep = ((c >= R1) | (i >= C1) | ((i + c) >= RCP)) & m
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
    # exact number of True entries of torch.triu(ones(R, C)).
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
        out = torch.full((cnt,), float('-inf'), dtype=x.dtype, device=x.device)
        flat = x.reshape(-1)
        TILE = 64
        nprog = (n + TILE - 1) // TILE
        _diag_masked_select_kernel[(nprog,)](
            flat, out, C, R1, C1, RCP, n, TILE=TILE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
