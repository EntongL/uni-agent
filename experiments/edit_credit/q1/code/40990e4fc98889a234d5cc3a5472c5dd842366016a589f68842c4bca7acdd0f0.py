import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X1, X2, OUT, N, B: tl.constexpr):
    row = tl.program_id(0)
    r = tl.arange(0, B)
    a = tl.load(X1 + row * N + r)
    b = tl.load(X2 + row * N + r)
    tl.store(OUT + row * N + r, a - b)


# ---- probe: tl.prod scalar-vs-vector + reshape+split fold, all on scalars ----
@triton.jit
def _probe_kernel(A, OP, OR, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    p = tl.prod(a, axis=0)
    tl.store(OP, p)                       # 0-dim store -> forces scalar reduction
    y = tl.reshape(a, (B // 2, 2))
    y0, y1 = tl.split(y)
    q = y0 * y1
    y2 = tl.reshape(q, (B // 4, 2))
    z0, z1 = tl.split(y2)
    w = z0 * z1
    tl.store(OR, w)


def _fingerprint(device):
    B = 8
    a = torch.arange(1, B + 1, dtype=torch.float32, device=device)
    trueprod = float(torch.prod(a).item())
    try:
        op = torch.zeros((), dtype=torch.float32, device=device)
        orr = torch.zeros((), dtype=torch.float32, device=device)
        _probe_kernel[(1,)](a, op, orr, B=B)
        print(f"[FP] tlprod={float(op.item())} fold={float(orr.item())} true={trueprod}", flush=True)
    except Exception as e:
        print(f"[FP] ERR {type(e).__name__}: {e}", flush=True)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        B = triton.next_power_of_2(N)
        out = torch.empty((M, N), dtype=x1.dtype, device=x1.device)
        _copy_kernel[(M,)](x1, x2, out, N, B=B)
        return out


ModelNew._fp = _fingerprint
