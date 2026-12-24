import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_rows_kernel(x_ptr, w_ptr, b_ptr, y_ptr, C, eps,
                    BC: tl.constexpr):
    # One program per row; row length C, LayerNorm over C.
    row = tl.program_id(0)
    offs = tl.arange(0, BC)
    mask = offs < C
    base = x_ptr + row * C
    xv = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(xv, 0) / C
    xc = xv - mean
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.rsqrt(var + eps)
    wt = tl.load(w_ptr + offs, mask=mask, other=0.0)
    bt = tl.load(b_ptr + offs, mask=mask, other=0.0)
    yv = xc * rstd * wt + bt
    tl.store(y_ptr + row * C + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("ln_weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("ln_bias", torch.zeros(num_channels, dtype=torch.float32))
        self.register_buffer("ln_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("ln_var", torch.zeros(1, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pl, pr, pt, pb = self.padding
        Hp = pt + pb
        Wp = pl + pr

        # 1) ZeroPad2d
        padded = torch.nn.functional.pad(x, (pl, pr, pt, pb), mode="constant", value=0)
        # 2) LN over channels -> LN over last dim of (B, Hp, Wp, C)
        rows = padded.permute(0, 2, 3, 1).reshape(-1, C).contiguous()
        y = torch.empty_like(rows)
        BC = max(8, triton.next_power_of_2(C))
        _ln_rows_kernel[(rows.shape[0],)](
            rows, self.ln_weight, self.ln_bias, y,
            C, self.eps,
            BC=BC,
        )
        # 3) inverse transpose -> (B, C, Hp, Wp)
        out = y.view(B, Hp, Wp, C).permute(0, 3, 1, 2)
        return out.contiguous()
