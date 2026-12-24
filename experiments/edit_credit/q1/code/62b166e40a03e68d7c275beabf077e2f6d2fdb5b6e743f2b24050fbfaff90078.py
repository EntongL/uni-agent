import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fold_kernel(A, OUT, N, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    x = a
    n = B
    while n > 1:
        h = n // 2
        y = tl.reshape(x, (h, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
        n = h
    tl.store(OUT, x)


@triton.jit
def _sum_scalar_test(A, OUT, N, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    s = tl.sum(a, axis=0)
    tl.store(OUT, s)


def _fingerprint(device):
    B = 8
    a = torch.arange(1, B + 1, dtype=torch.float32, device=device)
    out = torch.zeros((), dtype=torch.float32, device=device)
    _fold_kernel[(1,)](a, out, B, B=B)
    try:
        out2 = torch.zeros((), dtype=torch.float32, device=device)
        _sum_scalar_test[(1,)](a, out2, B, B=B)
        summ = float(out2.item())
    except Exception as e:
        summ = "ERR:" + type(e).__name__
    trueprod = float(torch.prod(a).item())
    print(f"[FINGERPRINT] fold={float(out.item())} sum_scalar={summ} true_prod={trueprod}", flush=True)
    return float(out.item())


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._fp = 0.0

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        B = triton.next_power_of_2(N)
        _fold_kernel[(M,)](x1 - x2, out, N, B=B)
        return out


ModelNew._fp = _fingerprint
