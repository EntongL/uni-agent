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


@triton.jit
def _lsp_fused_main(xp, wptr, blin_p, blp, outp,
                    in_f_rt, out_f_rt, n_bl_rt,
                    IN_F: tl.constexpr, NBLK: tl.constexpr):
    # one program per (b, o) output element
    b_i = tl.program_id(0)
    o_i = tl.program_id(1)

    ic = tl.arange(0, IN_F)
    im = ic < in_f_rt
    # x row b, length in_f
    xv = tl.load(xp + b_i * in_f_rt + ic, mask=im, other=0.0)
    # W row o_i, length in_f  (W row-major (out_f, in_f))
    wv = tl.load(wptr + o_i * in_f_rt + ic, mask=im, other=0.0)
    dotv = tl.sum(xv * wv)

    blin_v = tl.load(blin_p + o_i)

    # scalar sum of bias_list params (gathered into blp 1D buffer)
    bc = tl.arange(0, NBLK)
    bm = bc < n_bl_rt
    blvals = tl.load(blp + bc, mask=bm, other=0.0)
    blsum = tl.sum(blvals)

    total = dotv + blin_v + blsum
    # stable softplus(x) = log(1 + exp(x))
    sp = tl.where(total > 20.0, total, tl.log(1.0 + tl.exp(total)))

    tl.store(outp + b_i * out_f_rt + o_i, sp)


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

        n_bl = len(self.bias_list)
        # parameter gather into one contiguous buffer (data movement of consts);
        # operator math (matmul reduce + bias adds + softplus) executed in Triton.
        bl_flat = torch.stack([p.reshape(1) for p in self.bias_list], dim=0) \
            .reshape(n_bl).to(dt).contiguous()

        out = torch.empty((B2, n_outf), device=dev, dtype=dt)

        in_blk = _npow2(I2)
        bl_blk = _npow2(n_bl)

        _lsp_fused_main[(B2, n_outf)](
            xf, w_rowmajor, b_lin, bl_flat, out,
            I2, n_outf, n_bl,
            IN_F=in_blk, NBLK=bl_blk,
        )
        return out
