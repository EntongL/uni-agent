import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fold_kernel(A, OUT, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    x = a
    if B > 1:
        y = tl.reshape(x, (B // 2, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 2:
        y = tl.reshape(x, (B // 4, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 4:
        y = tl.reshape(x, (B // 8, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 8:
        y = tl.reshape(x, (B // 16, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    tl.store(OUT, x)


@triton.jit
def _sum_scalar_test(A, OUT, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    s = tl.sum(a, axis=0)
    tl.store(OUT, s)


@triton.jit
def _prod_test(A, OUT, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(A + r)
    p = tl.prod(a, axis=0)
    tl.store(OUT, p)


def _fingerprint(device):
    B = 8
    a = torch.arange(1, B + 1, dtype=torch.float32, device=device)
    trueprod = float(torch.prod(a).item())

    out = torch.zeros((), dtype=torch.float32, device=device)
    _fold_kernel[(1,)](a, out, B=B)
    fold = float(out.item())

    out2 = torch.zeros((), dtype=torch.float32, device=device)
    try:
        _sum_scalar_test[(1,)](a, out2, B=B)
        summ = float(out2.item())
    except Exception as e:
        summ = "ERR:" + type(e).__name__

    out3 = torch.zeros((), dtype=torch.float32, device=device)
    try:
        _prod_test[(1,)](a, out3, B=B)
        prod = float(out3.item())
    except Exception as e:
        prod = "ERR:" + type(e).__name__

    print(f"[FINGERPRINT] fold={fold} sum_scalar={summ} prod={prod} true_prod={trueprod}", flush=True)
    return fold


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        B = triton.next_power_of_2(N)
        _fold_kernel[(M,)](x1 - x2, out, B=B)
        return out


ModelNew._fp = _fingerprint
