import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_rsavg(xp, op, B, C, L, OL, K, S, P, BL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    cb = tl.program_id(2)
    o = cb * BL + tl.arange(0, BL)
    mrow = o < OL
    base_in = xp + ((b * C) + c) * L
    base_out = op + ((b * C) + c) * OL
    r = tl.zeros((BL,), dtype=tl.float32)
    cnt = tl.zeros((BL,), dtype=tl.float32)
    for j in tl.range(0, K):
        n = o * S - P + j
        mn = (n >= 0) & (n < L) & mrow
        xv = tl.load(base_in + n, mask=mn, other=0.0).to(tl.float32)
        w = tl.rsqrt(tl.abs(xv) + 1e-5)
        r += tl.where(mn, w, 0.0)
        cnt += mn.to(tl.float32)
    res = r / cnt
    tl.store(base_out + o, res, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OL = (L + 2 * P - K) // S + 1
        out32 = torch.empty((B, C, OL), dtype=torch.float32, device=x.device)
        BL = 64
        oc_blocks = triton.cdiv(OL, BL)
        _k_rsavg[(B, C, oc_blocks)](
            x, out32,
            B, C, L, OL,
            K, S, P,
            BL=BL,
        )
        res = out32.to(x.dtype)
        if res.shape[0] == 1 and x.dim() == 2:
            res = res[0]
        return res


def get_inputs():
    return [torch.randn(128, 32, 128)]


def get_init_inputs():
    return [3, 2, 1]


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import reference as _ref
        torch.manual_seed(0)
        r = _ref.Model(*_ref.get_init_inputs())
        n = ModelNew(*get_init_inputs())
        xi = torch.randn(128, 32, 128)
        rr = r(xi).float()
        cc = n(xi).float()
        print("shapes", tuple(rr.shape), tuple(cc.shape))
        print("allclose", bool(torch.allclose(rr, cc, rtol=2e-5, atol=1e-6)))
        print("maxerr", (rr - cc).abs().max().item())
        print("meanrel", ((rr - cc).abs() / (rr.abs() + 1e-6)).mean().item())
    except Exception as e:
        print("selfcheck unavailable:", repr(e))
