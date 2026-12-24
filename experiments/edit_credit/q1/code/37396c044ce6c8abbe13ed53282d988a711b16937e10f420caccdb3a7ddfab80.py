import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, out_ptr, N, BS: tl.constexpr):
    start = tl.program_id(0) * BS
    offs = start + tl.arange(0, BS)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sp = tl.maximum(x, 0.0) + tl.log(tl.exp(-tl.abs(x)) + 1.0)
    mish = x * sp
    y = mish / 2.0
    h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)
    tl.store(out_ptr + offs, h.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xcpu = x.detach().to("cpu", torch.float32).contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BS = 1024
        _mish_hardsigmoid_kernel[(triton.cdiv(N, BS),)](x, out, N, BS=BS)
        o = out.detach().to("cpu", torch.float32).contiguous()
        # fp16-vs-fp16 residual = |my_fp16 - fp16(torch_mish(x)/2 -> hs)|
        g = F.hardsigmoid(F.mish(xcpu) / 2.0)
        def u32(t):
            return t.view(torch.int32).numpy().astype("uint32")
        def hist(a, b):
            d = (u32(a).astype("int64") - u32(b).astype("int64"))
            import collections
            c = collections.Counter(int(v) for v in d[d != 0].tolist())
            return int((d != 0).sum()), c.most_common(6)
        neq16, h16 = hist(o.half().float(), g.half().float())
        neq32, h32 = hist(o, g)
        # max fp16-vs-fp16 residual vs allowed (worst bin)
        a = o.half().float(); b = g.half().float()
        rel = (a - b).abs() / torch.clamp(b.abs(), min=1e-5)
        info = {
            "fp16_vs_fp16_neq": neq16, "fp16_vs_fp16_hist": h16,
            "fp32_vs_fp32_neq": neq32, "fp32_hist_top": h32[:3],
            "max_fp16_abserr": float((a - b).abs().max()),
            "max_fp16_relerr": float(rel.max()),
            "fp16_err_gt_allowed_frac": float(((a - b).abs() > 1e-5 + 1.220703125e-4 * b.abs()).float().mean()),
        }
        import json
        raise AssertionError("DIAG2::" + json.dumps(info))
        return out
