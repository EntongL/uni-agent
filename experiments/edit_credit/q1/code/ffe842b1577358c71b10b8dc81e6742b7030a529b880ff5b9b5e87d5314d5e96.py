import torch
import torch.nn as nn
import triton
import triton.language as tl


# One program per row of E features. Reduces in fp32, applies affine, stores
# in the input element dtype. Matches nn.LayerNorm (biased var, ddof=0).
@triton.jit
def _ln_rows_kernel(x_ptr, w_ptr, b_ptr, y_ptr, eps, E,
                    OUT_FP32: tl.constexpr, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    base = row * E
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    xv = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xv, 0) / E
    xc = tl.where(mask, xv - mean, 0.0)
    var = tl.sum(xc * xc, 0) / E
    rstd = 1.0 / tl.sqrt(var + eps)
    wt = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bs = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    yv = xc * rstd * wt + bs
    if OUT_FP32:
        tl.store(y_ptr + base + offs, yv, mask=mask)
    else:
        tl.store(y_ptr + base + offs, yv.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        # Exact nn.LayerNorm defaults: weight=ones, bias=zeros.
        self.weight = nn.Parameter(torch.ones(self.embedding_dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        E = self.embedding_dim
        eps = self.eps
        dev = x.device
        oshape = torch.squeeze(x).shape

        # Work entirely in fp32 for the reduction/affine to match the float32
        # reference path, then cast the stored result back to the input dtype.
        xs32 = torch.squeeze(x).to(torch.float32).reshape(-1)
        total = xs32.numel()
        nrow = total // E
        out_fp32 = torch.empty((total,), dtype=torch.float32, device=dev)

        wt = self.weight.to(device=dev, dtype=torch.float32).reshape(-1)
        bt = self.bias.to(device=dev, dtype=torch.float32).reshape(-1)

        block_e = max(16, triton.next_power_of_2(E))
        _ln_rows_kernel[(nrow,)](
            xs32, wt, bt, out_fp32, eps, E,
            OUT_FP32=True, BLOCK_E=block_e,
        )
        return out_fp32.to(x.dtype).reshape(oshape)
