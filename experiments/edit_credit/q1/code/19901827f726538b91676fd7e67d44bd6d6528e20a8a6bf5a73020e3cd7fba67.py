import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(
    x_ptr, out_ptr, N, BS: tl.constexpr,
):
    start = tl.program_id(0) * BS
    offs = start + tl.arange(0, BS)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ex = tl.exp(x)
    sp = tl.where(x > 20.0, x, tl.log(ex + 1.0))
    mish = x * sp
    y = mish / 2.0
    h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)
    tl.store(out_ptr + offs, h.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xcpu = x.detach().to("cpu", torch.float32).contiguous()
        g = F.hardsigmoid(F.mish(xcpu) / 2.0)          # fp32 golden (CPU)
        out = torch.empty_like(x)
        N = x.numel()
        BS = 1024
        _mish_hardsigmoid_kernel[(triton.cdiv(N, BS),)](x, out, N, BS=BS)
        o = out.detach().to("cpu", torch.float32).contiguous()

        def u32(t):
            return t.view(torch.int32).numpy().astype("uint32")
        def ulphist(a, b):
            d = (u32(a).astype("int64") - u32(b).astype("int64"))
            import collections
            c = collections.Counter(int(v) for v in d[d != 0].tolist())
            return c.most_common(6)

        g16 = g.half().float()                          # fp16-quantized golden
        ofp16 = o.half().float()
        sgn = torch.sign(g - o)
        sgn16 = torch.sign(g16 - ofp16)
        disagree = float(((sgn != sgn16) & (o != g)).float().mean())

        info = {
            "N": int(N), "dt": str(x.dtype),
            "gmean": float(g.mean()), "gmin": float(g.min()), "gmax": float(g.max()),
            "golden_fp16_neq": int((g16 != g).sum()),
            "golden_fp16_ulphist": ulphist(g16, g),
            "my_fp16_neq_g16": int((ofp16 != g16).sum()),
            "my_fp32_neq_g": int((o != g).sum()),
            "my_fp32_ulphist": ulphist(o, g),
            "fp16_vs_fp32_disagree_frac": disagree,
            "golden_fp32_spread_bits": int(u32(g).max() - u32(g).min()),
        }
        import json
        raise AssertionError("DIAG::" + json.dumps(info))
        return out
