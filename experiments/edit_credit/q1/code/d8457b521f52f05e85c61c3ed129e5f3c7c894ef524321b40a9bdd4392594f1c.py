import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(
    X, OUT, W, B,
    C, Hc, Wc, Hp, Wp,
    PL, PT,
    eps,
    BC: tl.constexpr,
    BS: tl.constexpr,
):
    b = tl.program_id(0)
    ps = tl.program_id(1)

    s = ps * BS + tl.arange(0, BS)             # [S] flat output spatial index
    HpWp = Hp * Wp
    s_ok = s < HpWp
    hp = s // Wp                               # [S]
    wp = s % Wp                                # [S]

    in_h = hp - PT
    in_w = wp - PL
    valid = s_ok & (in_h >= 0) & (in_h < Hc) & (in_w >= 0) & (in_w < Wc)  # [S]

    c = tl.arange(0, BC)                       # [BC] (BC >= C, next_pow2)
    c_ok = c < C
    m2d = c_ok[:, None] & valid[None, :]       # [BC, S]

    Xb = X + b * (C * Hc * Wc)
    OB = OUT + b * (C * HpWp)

    # x[c, s] = Xb[c, in_h, in_w]  (padded region contributes 0, masked)
    x_off = (c[:, None] * (Hc * Wc)
             + in_h[None, :] * Wc
             + in_w[None, :])                  # [BC, S]
    x = tl.load(Xb + x_off, mask=m2d, other=0.0)   # [BC, S]

    # LayerNorm stats over channel axis (axis 0), divide by real C
    mean = tl.sum(x, axis=0) / C               # [S]
    xc = x - mean[None, :]                     # [BC, S]
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)            # [S]

    # weight/bias are 1-D [C]; index by output channel coord c
    wv = tl.load(W + c, mask=c_ok, other=0.0)  # [BC]
    bv = tl.load(B + c, mask=c_ok, other=0.0)  # [BC]

    y = (xc * wv[:, None] + bv[:, None]) * rstd[None, :]   # [BC, S]

    # out[b, c, hp, wp]
    o_off = c[:, None] * HpWp + s[None, :]     # [BC, S]
    tl.store(OB + o_off, y, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self._padding = padding  # tuple (left, right, top, bottom)
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        B, C, Hc, Wc = x.shape
        PL, PR, PT, PB = self._padding
        Hp = Hc + PT + PB
        Wp = Wc + PL + PR
        HpWp = Hp * Wp
        eps = self.layer_norm.eps

        x = x.contiguous()
        w = self.layer_norm.weight.contiguous()
        bpar = self.layer_norm.bias.contiguous()
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        BC = triton.next_power_of_2(C)
        BS = 32
        grid = (B, triton.cdiv(HpWp, BS))
        _pad_ln_kernel[grid](
            x, out, w, bpar,
            C=C, Hc=Hc, Wc=Wc, Hp=Hp, Wp=Wp,
            PL=PL, PT=PT,
            eps=eps,
            BC=BC, BS=BS,
        )

        # ---- DIAGNOSTICS (device-local; avoids any cross-list subtraction) ----
        try:
            ref = nn.ZeroPad2d((PL, PR, PT, PB))(x)
            ref = self.layer_norm(ref.transpose(1, -1)).transpose(1, -1)
            diff = (out - ref.contiguous()).abs()
            print("[DIAG] x_in_stride=", tuple(x.stride()), "contig=", x.is_contiguous(), flush=True)
            print("[DIAG] out_shape=", tuple(out.shape), "out_contig=", out.is_contiguous(),
                  "ref_contig=", ref.is_contiguous(), "ref_shape=", tuple(ref.shape), flush=True)
            print("[DIAG] w=", w.tolist(), "b=", bpar.tolist(), "eps=", eps, flush=True)
            print("[DIAG] out_flat[37:46]=", out.contiguous().flatten()[37:46].tolist(), flush=True)
            print("[DIAG] ref_flat[37:46]=", ref.contiguous().flatten()[37:46].tolist(), flush=True)
            print("[DIAG] out_flat[21016:21018]=", out.contiguous().flatten()[21016:21018].tolist(), flush=True)
            print("[DIAG] ref_flat[21016:21018]=", ref.contiguous().flatten()[21016:21018].tolist(), flush=True)
            print("[DIAG] max_abs_diff=", float(diff.max()), "mean=", float(diff.mean()),
                  "frac_gt_atol=", float((diff > 1e-5).float().mean()), flush=True)
            # out[c,hp,wp] vs ref[c,hp,wp] per-c slice max for c=0,1,2 (b=0)
            for cc in range(C):
                print("[DIAG] c=%d maxdiff=%.4e" % (cc, float(diff[0, cc].max())), flush=True)
        except Exception as _e:  # never break the real return path
            print("[DIAG] error:", repr(_e), flush=True)
        # ----------------------------------------------------------------------

        x2 = out.transpose(1, -1)
        x3 = x2.transpose(1, -1)
        return x3
