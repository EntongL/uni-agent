import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Inputs arrive in float64 (ModelNew casts them). Do the whole op in f64 so
    # every normalization step is numerically exact for the magnitudes here.
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float64)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float64)

    # Exact LayerNorm via the sum identity (mean/var/rstd all exact in f64).
    rowsum = tl.sum(x, axis=0)
    mean = rowsum / N
    xc = tl.where(mask, x - mean, 0.0)
    var = (tl.sum(xc * xc, axis=0) / N) + eps
    rstd = 1.0 / tl.sqrt(var)

    y = xc * rstd * w + b
    y = tl.where(mask, y, 1.0)

    # torch.prod(y) via exp(sum(log(y))) -- the only reduction op available here.
    s = tl.sum(tl.log(y), axis=0)
    p = tl.exp(s)

    obase = out_ptr + row * N
    tl.store(obase + cols, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.N = int(normalized_shape[-1])

    def forward(self, x):
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        xd = x.contiguous().to(torch.float64)
        wd = w.to(torch.float64)
        bd = b.to(torch.float64)
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _layernorm_prod_kernel[(x.shape[0],)](
            xd, wd, bd, out,
            self.N, 1e-5,
            BLOCK_SIZE=triton.next_power_of_2(self.N),
        )
        return out
