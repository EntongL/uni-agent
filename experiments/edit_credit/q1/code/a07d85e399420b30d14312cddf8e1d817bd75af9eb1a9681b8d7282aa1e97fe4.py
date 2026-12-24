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
    # one program handles one row of N elements (padded to BLOCK_SIZE)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # LayerNorm computes in fp32 internally, output cast back to input dtype
    y = (xc * rstd * w + b).to(X_ptr.dtype.element_ty)

    # product over the row (dim=1): pull each element yy[k] out with
    # tl.where(offs == k, yy, 0.0) then tl.sum (a single guaranteed
    # reduction); multiply the extracted scalars in element order, which
    # matches torch.prod's left-fold. Padded lanes -> 1.0 (identity).
    yy = tl.where(mask, y.to(tl.float32), 1.0)
    prod = tl.zeros((), tl.float32) + 1.0
    for k in tl.static_range(BLOCK_SIZE):
        prod = prod * tl.sum(tl.where(offs == k, yy, 0.0), 0)
    prod = prod.to(X_ptr.dtype.element_ty)
    tl.store(OUT_ptr, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        # normalized_shape is a tuple/list/int describing the last dim(s)
        if isinstance(normalized_shape, (tuple, list)):
            N = 1
            for d in normalized_shape:
                N *= d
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
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _ln_prod_kernel[(M,)](
            x, self.weight, self.bias, out,
            self.N, self.eps,
            BLOCK_SIZE=triton.next_power_of_2(self.N),
        )
        return out
