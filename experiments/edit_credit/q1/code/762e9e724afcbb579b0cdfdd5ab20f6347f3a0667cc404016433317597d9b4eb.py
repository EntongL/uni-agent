import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_d1_kernel(x_ptr, out_ptr, scalar_ptr,
                    S, P,
                    Nf: tl.constexpr,
                    BSZ: tl.constexpr, BSZ_TOT,
                    TILE: tl.constexpr):
    p = tl.program_id(0)
    s = tl.program_id(1)

    b0 = p * BSZ_TOT
    r0 = s * TILE
    r1 = tl.arange(0, TILE)
    c1 = r1 < P

    base = tl.arange(0, BSZ)
    bf = base[None, :]
    bm = (b0 + bf) < S
    r = r0 + r1
    rmask = r < P

    acc = tl.zeros((TILE, BSZ), dtype=x_ptr.dtype.element_ty)
    for k in tl.static_range(Nf):
        off = p * (S * P) + r[:, None] + ((b0 + bf) * Nf + k) * S * P
        m = (rmask[:, None] & bm)
        x = tl.load(x_ptr + off, mask=m, other=0.0)
        acc += x

    acc = acc / (S * P)
    sc = tl.load(scalar_ptr)
    acc = acc * sc

    ooff = p * (S * P) + r[:, None] + (b0 + bf) * S * P
    tl.store(out_ptr + ooff, acc, mask=(rmask[:, None] & bm))


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = int(num_features)
        self._nfeats = int(num_features)
        self.scalar_tensor = torch.scalar_tensor(1.0)
        try:
            self._scalar = float(self.scalar_tensor)
        except Exception:
            self._scalar = float(self.scalar_tensor.item())

    def forward(self, x):
        if x.numel() == 0:
            return torch.empty_like(x.mean(dim=1, keepdim=True))
        if x.dim() != 4:
            xf = x.reshape(x.shape[0], self._nfeats, 1, -1)
        else:
            xf = x
        B, Nf, S, P = xf.shape
        xf = xf.contiguous()
        out = torch.empty((B, 1, S, P), dtype=xf.dtype, device=xf.device)

        scalar_cpu = torch.full((1,), self._scalar, dtype=xf.dtype, device="cpu")
        scalar_dev = scalar_cpu.to(x.device)

        TILE = 64
        P_TOT = triton.cdiv(P, TILE)
        BSZ = 8
        BSZ_TOT = triton.cdiv(B, BSZ)
        grid = (BSZ_TOT, P_TOT)
        _mean_d1_kernel[grid](xf, out, scalar_dev, S, P,
                              Nf=self._nfeats,
                              BSZ=BSZ, BSZ_TOT=BSZ_TOT, TILE=TILE)
        return out
