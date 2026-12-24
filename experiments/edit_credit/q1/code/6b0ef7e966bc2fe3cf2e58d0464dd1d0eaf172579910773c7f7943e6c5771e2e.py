import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rot90_gt_kernel(X, Out, S0, S1, S2, R2, threshold,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    plane = S1 * S2

    # decompose pid into (i0, i1, i2) with X/Out strides (S1*S2, S2, 1)
    i0 = pid // plane
    rem = pid - i0 * plane
    i1 = rem // S2
    i2 = rem - i1 * S2

    # rotated-plane mapping (transpose direction): out[r, c] = x[r, S2-1-c]
    r = offs // S2
    c = offs % S2
    sr = r
    sc = S2 - 1 - c
    src_off = sr * S2 + sc

    x_base = (i0 * S1 * S2 + i1 * S2 + i2) * R2
    b = tl.load(X + x_base + src_off)
    m = (b > threshold).to(tl.int8)
    out_off = (i0 * S1 * S2 + i1 * S2 + i2) * R2 + r * S2 + c
    tl.store(Out + out_off, m)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        shp = self.tensor.shape
        S0, S1, S2 = shp[0], shp[1], shp[2]
        R2 = self.tensor.numel() // (S0 * S1 * S2)
        nplanes = S0 * S1 * S2
        out = torch.empty(self.tensor.shape, dtype=torch.bool, device=self.tensor.device)

        plane = S1 * S2
        BLOCK_SIZE = triton.next_power_of_2(plane)
        _rot90_gt_kernel[(nplanes,)](
            self.tensor, out, S0, S1, S2, R2, threshold, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
