import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from kernelgym_bench.harness import (
    get_inputs as _hg,
    get_init_inputs as _hi,
)


def _rs_avg1d_kernel(xp, op, B, C, L, OL, K, S, P, BL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oc = tl.program_id(2)
    o = oc * BL + tl.arange(0, BL)
    mo = o < OL
    base_in = xp + ((b * C) + c) * L
    base_out = op + ((b * C) + c) * OL
    r = tl.zeros((BL,), dtype=tl.float32)
    cnt = tl.zeros((BL,), dtype=tl.float32)
    for j in tl.range(0, K):
        n = o * S - P + j
        mn = (n >= 0) & (n < L) & mo
        xv = tl.load(base_in + n, mask=mn, other=0.0).to(tl.float32)
        w = tl.rsqrt(tl.abs(xv) + 1e-5)
        r += tl.where(mn, w, 0.0)
        cnt += mn.to(tl.float32)
    res = r / cnt
    tl.store(base_out + o, res, mask=mo)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x):
        K = self.kernel_size
        S = self.stride
        P = self.padding
        xf = x.contiguous()
        if xf.dim() == 2:
            xf = xf.unsqueeze(0)
        B, C, L = xf.shape
        OL = (L + 2 * P - K) // S + 1
        dt = xf.dtype
        x32 = xf.float()
        o32 = torch.empty((B, C, OL), dtype=torch.float32, device=x32.device)
        BL = 64
        _rs_avg1d_kernel[(B, C, triton.cdiv(OL, BL))](
            x32, o32, B, C, L, OL, K, S, P, BL=BL,
        )
        if dt == torch.float16:
            res = o32.half()
        elif dt == torch.bfloat16:
            res = o32.bfloat16()
        else:
            res = o32
        if x.dim() == 2:
            res = res[0]
        return res


if __name__ == "__main__":
    torch.manual_seed(0)
    import importlib.util
    _p = __file__.rsplit("/output/", 1)[0] + "/reference.py"
    _s = importlib.util.spec_from_file_location("_ref400", _p)
    _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
    _in = list(_m.get_inputs())
    _x0 = _in[0]
    print("INPUT fp16=", _x0.dtype == torch.float16, "shape", tuple(_x0.shape))
    print("numel=", _x0.numel(), "elems", _x0.numel() == 128000)
    _ref = _m.Model(*_m.get_init_inputs())
    _new = ModelNew(*_hi())
    _x = _in[0].contiguous()
    _r32 = _ref.float()(_x.float())
    _n32 = _new.float()(_x.float())
    print("fp32-mirror ALLCLOSE=", bool(torch.allclose(_r32, _n32, rtol=2e-5, atol=1e-6)), "maxerr=", float((_r32 - _n32).abs().max().item()))
    _r16 = _ref(_x)
    _n16 = _new(_x)
    print("fp16-out dtype-match=", _n16.dtype == _r16.dtype, "fp16 maxerr=", float((_r16.float() - _n16.float()).abs().max().item()))
    print("C400 fp32-mirror PASS=", bool(torch.allclose(_r32, _n32, rtol=2e-5, atol=1e-6)))
