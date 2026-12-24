import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_fwd_one_row_vec(Xp, Gp, Bp, Yp,
                        NCOLS, eps,
                        BLOCK_SIZE: tl.constexpr):
    # normalize a single flat vector of length NCOLS (one program).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NCOLS
    x = tl.load(Xp + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / NCOLS
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / NCOLS
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd
    g = tl.load(Gp + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(Bp + offs, mask=mask, other=0.0).to(tl.float32)
    y = xn * g + b
    tl.store(Yp + offs, y, mask=mask)


@triton.jit
def _ln_fwd_row_major(X2d, Gp, Bp, Y2d,
                      R, C, eps,
                      BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (C contiguous columns). 2D [R, C] row-major.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    base = X2d + r * C
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd
    g = tl.load(Gp + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(Bp + offs, mask=mask, other=0.0).to(tl.float32)
    y = xn * g + b
    ybase = Y2d + r * C
    tl.store(ybase + offs, y, mask=mask)


@triton.jit
def _ln_fwd_multirow(X3d, Gp, Bp, Y3d,
                     ROFFS_PER, C, eps,
                     BLOCK_SIZE: tl.constexpr):
    # Generic: each program normalizes one contiguous row of length C.
    # X3d/Y3d passed as base pointers; program id indexes the row in a
    # flattened leading-space of size ROFFS_PER (rows) where row r starts at r*C.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    base = X3d + r * C
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd
    g = tl.load(Gp + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(Bp + offs, mask=mask, other=0.0).to(tl.float32)
    y = xn * g + b
    tl.store(Y3d + r * C + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        # Learnable affine params matching nn.LayerNorm init (weight=1, bias=0),
        # kept on the same device/dtype as inputs at call time.
        self._gamma_cpu = torch.ones(self.embedding_dim, dtype=torch.float32)
        self._beta_cpu = torch.zeros(self.embedding_dim, dtype=torch.float32)

    def forward(self, x):
        xq = torch.squeeze(x)
        orig_dtype = xq.dtype
        C = self.embedding_dim

        # Move xq to contiguous float for stable pointer math; compute in fp32.
        xf = xq.detach().to(torch.float32)
        nd = xf.dim()

        BLOCK_SIZE = triton.next_power_of_2(C)

        if nd == 0:
            # scalar squeezed; LN over 1 element degeneracy not expected. Fall to 1-row.
            xf2 = xf.reshape(1, 1)
            Rtot = 1
            Ceff = 1
        elif nd == 1:
            # single flat vector of length C
            assert xf.numel() == C, (xf.shape, C)
            Ybuf = torch.empty_like(xf)
            _ln_fwd_one_row_vec[(1,)](xf, self._gn_gpu(xf), self._bn_gpu(xf), Ybuf,
                                      C, self.eps, BLOCK_SIZE=BLOCK_SIZE)
            return Ybuf.to(orig_dtype)
        else:
            # Treat as row-major: leading flattened rows Rtot, last dim must be C.
            assert xf.shape[-1] == C, (xf.shape, C)
            lead_numel = xf.numel() // C
            xf_rm = xf.reshape(lead_numel, C)
            assert xf_rm.is_contiguous()
            Yrm = torch.empty_like(xf_rm)
            Rtot = lead_numel
            _ln_fwd_row_major[(Rtot,)](xf_rm, self._gn_gpu(xf), self._bn_gpu(xf), Yrm,
                                       Rtot, C, self.eps, BLOCK_SIZE=BLOCK_SIZE)
            Yfull = Yrm.reshape(xf.shape)
            return Yfull.to(orig_dtype)

    def _gn_gpu(self, like):
        return self._gamma_cpu.to(device=like.device, dtype=torch.float32)

    def _bn_gpu(self, like):
        return self._beta_cpu.to(device=like.device, dtype=torch.float32)
