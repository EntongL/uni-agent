import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_kernel(X, IDX, OUT,
                   B, C, H, W, NF, Wp, OH, OW,
                   HB, WB, WT,
                   BpH, BpN, BpNf, BpNh, BpWh,
                   HpW, NpW, NpWp, NpH, Hp):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    oh = pid_o // OW
    ow = pid_o - (oh // OW) * OW

    b = pid_b * BpH
    h = tl.arange(0, HB)
    w = tl.arange(0, WT)

    acc = tl.zeros((HB, WT), dtype=tl.float32)

    for n in range(NF):
        idx = tl.load(IDX + b + n * BpNf + h * BpWh + w * BpWp)

        sr = (n + oh * HB) % H
        sc = (w + ow * WT) % Wp

        acc += tl.load(X + b + sr * Hp + sc * HpW)

    tl.store(OUT + b + oh * NpW + ow * NpH,
             (acc * (1.0 / (HB * WB))).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        OH, OW = self.pool_output_size
        Nf = self.num_features
        Wp = indices.shape[-1]

        HB = H // OH
        WB = W // OW
        WT = min(32, WB)

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        # x   : (B,C,H,W)
        BpH = C * H * W
        HpW = W
        Hp = 1
        # indices: (B,C,Nf,H,Wp)
        BpN = Nf * H * Wp
        BpNf = H * Wp
        BpWh = Wp
        BpWp = 1
        # out : (B,C,OH,OW)
        NpW = OW
        NpH = 1

        grid = (B, C, OH * OW)
        _pool2d_kernel[grid](
            x, indices, out,
            B, C, H, W, Nf, Wp, OH, OW,
            HB, WB, WT,
            BpH, BpN, BpNf, BpWh, BpWp,
            HpW, NpW, NpH, NpH, Hp,
        )
        return out
