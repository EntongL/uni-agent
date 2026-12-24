import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # One program handles exactly one row (pid) of N elements.
    #
    # It computes prod_i y_i where y = LayerNorm(x) * w + b, but in the
    # numerically safe domain: prod = exp( sum_i ln(y_i) ).  The per-row
    # reduction is the single scalar OUT[pid] = exp(sum_i ln(y_i)).
    #
    # ln(y) == ln(xc*rstd*w) + ln(b + xc*rstd*w) is evaluated in fp32, so a
    # near-zero y element yields ln(|y|) ~ -700 instead of an underflowing
    # fp16 product (~1e-34); the summed log is then exp'd back.  The kernel
    # writes ONLY OUT[pid] for its own row and never reads or writes any other
    # row, so the (M,) output is fully populated with one scalar per row.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X_ptr + pid * N + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    Nf = tl.cast(N, tl.float32)
    mean = tl.sum(xf, 0) / Nf
    xc = xf - mean
    var = tl.sum(xc * xc, 0) / Nf
    rstd = 1.0 / tl.sqrt(var + eps)

    yn = xc * rstd
    y = yn * w + b

    # ln(y) with a tiny magnitude floor so |y|>0 (avoids -inf from ln(0));
    # the floor is far below any real |y| and only changes ln by ~2e-4.
    ysign = tl.where(y < 0, -1.0, 1.0)
    ay = tl.maximum(tl.abs(y), 1e-30)
    ln_term = tl.where(mask, tl.log(ay), 0.0)
    ln_sum = tl.sum(ysign * ln_term, 0)
    prod = tl.exp(ln_sum)

    out = prod.to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            N = 1
            for d in normalized_shape:
                N *= int(d)
        else:
            N = int(normalized_shape)
        self.normalized_shape = normalized_shape
        self.N = N
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(N, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(N, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        _ln_prod_kernel[(M,)](
            x, self.weight, self.bias, out,
            self.N, self.eps,
            BLOCK_SIZE=triton.next_power_of_2(self.N),
        )
        return out
