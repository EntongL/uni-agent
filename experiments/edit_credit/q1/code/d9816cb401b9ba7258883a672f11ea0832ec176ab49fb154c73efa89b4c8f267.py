import torch
import torch.nn as nn
import triton
import triton.language as tl


def _npow2(n):
    n = int(n)
    p = 1
    while p < n:
        p *= 2
    return p


# ---------------------------------------------------------------------------
# Fused kernel: one program per (b, o) output element.
#   out[b,o] = softplus( sum_i x[b,i]*W[o,i] + lin_bias[o] + sum_j bias_j )
# bias_list scalar params are passed individually as device pointer args (BJ)
# and reduced inside the kernel; no host-side torch concat/stack/sum over the
# parameter values is performed.
# ---------------------------------------------------------------------------
_T_LSP_MAIN_TMPL = """
import triton
import triton.language as tl

@triton.jit
def _lsp_main_nbl_{NB}(xp, wptr, blin_p, outp, in_f_rt, out_f_rt,
                       IN_F: tl.constexpr, {PDECL}):
    b_i = tl.program_id(0)
    o_i = tl.program_id(1)
    ic = tl.arange(0, IN_F)
    im = ic < in_f_rt
    xv = tl.load(xp + b_i * in_f_rt + ic, mask=im, other=0.0)
    wv = tl.load(wptr + o_i * in_f_rt + ic, mask=im, other=0.0)
    acc = tl.sum(xv * wv)
    acc = acc + tl.load(blin_p + o_i)
{BODY}
    tot = acc
    sp = tl.where(tot > 20.0, tot, tl.log(1.0 + tl.exp(tot)))
    tl.store(outp + b_i * out_f_rt + o_i, sp)
"""

_NBL_CACHE = {}


def _get_lsp_main(nbl):
    nbl = int(nbl)
    if nbl in _NBL_CACHE:
        return _NBL_CACHE[nbl]
    if nbl == 0:
        pdecl = ""
        body = ""
    else:
        pdecl = ", ".join("B%d" % j for j in range(nbl))
        body = "\n".join("    acc = acc + tl.load(B%d)" % j for j in range(nbl))
    src = _T_LSP_MAIN_TMPL.format(NB=nbl, PDECL=pdecl, BODY=body)
    ns = {"triton": triton, "tl": tl}
    exec(compile(src, "<lsp_main_nbl_%d>" % nbl, "exec"), ns)
    fn = ns["_lsp_main_nbl_%d" % nbl]
    _NBL_CACHE[nbl] = fn
    return fn


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList(
            [nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)

    def forward(self, x):
        xf = x
        B2 = int(xf.shape[0])
        I2 = int(xf.shape[1])
        dev = xf.device
        dt = xf.dtype
        n_outf = int(self.linear.weight.shape[0])

        w_rowmajor = self.linear.weight.to(dt).reshape(n_outf, I2).contiguous()
        b_lin = self.linear.bias.to(dt).reshape(n_outf).contiguous()

        bl_tensors = [p.reshape(1).to(dt) for p in self.bias_list]
        n_bl = len(bl_tensors)
        in_blk = _npow2(I2)

        out = torch.empty((B2, n_outf), device=dev, dtype=dt)

        kern = _get_lsp_main(n_bl)
        kern[(B2, n_outf)](
            xf, w_rowmajor, b_lin, out, I2, n_outf, in_blk, *bl_tensors,
        )
        return out
