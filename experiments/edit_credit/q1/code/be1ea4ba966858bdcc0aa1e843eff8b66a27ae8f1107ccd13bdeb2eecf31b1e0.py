import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_kernel(X, IDX, OUT,
                   B, C, H, W, NF, Wp, OH, OW,
                   HB, WB, WT):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    oh = pid_o // OW
    ow = pid_o - (oh // OW) * OW

    base = (pid_b * C + pid_c)

    h_ar = tl.arange(0, HB)
    w_ar = tl.arange(0, WT)
    acc = tl.full((HB, WT), 0, tl.float32)

    for n in range(NF):
        idx = tl.load(IDX + ((base * NF + n) * H + h_ar) * Wp + w_ar)

        src_row = (n + oh * HB) % H
        src_col = (w_ar + ow * WT) % Wp

        acc += tl.load(X + (base * H + src_row) * W + src_col)

    out_ptr = OUT + (base * OH + oh) * OW + ow
    tl.store(out_ptr, (acc * (1.0 / (HB * WB))).to(OUT.dtype.element_ty))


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

        grid = (B, C, OH * OW)
        _pool2d_kernel[grid](
            x, indices, out,
            B, C, H, W, Nf, Wp, OH, OW,
            HB, WB, WT,
        )
        return out
