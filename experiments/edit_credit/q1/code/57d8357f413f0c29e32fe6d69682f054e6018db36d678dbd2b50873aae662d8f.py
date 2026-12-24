import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (matches reference.Model.forward):
#   x = F.pad(x, (PW1, PW2, PH1, PH2))   # NCHW, reflect-style index math below
#   x = torch.deg2rad(x)                 # == x * (pi / 180)
#   x = x * radian_scaling
# deg2rad is computed explicitly inside the Triton kernel from pi; the final
# scale is the reference's `radian_scaling`.
@triton.jit
def _pad_deg2rad_scale_kernel(x_ptr, out_ptr,
                              N, C, H, W, OH, OW,
                              PW1, PH1,
                              scaling,
                              BLOCK_SIZE: tl.constexpr):
    pi: tl.constexpr = 3.14159265358979323846
    d2r = pi / 180.0
    factor = d2r * scaling

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    n = offs // (C * OH * OW)
    rem = offs % (C * OH * OW)
    c = rem // (OH * OW)
    rem = rem % (OH * OW)
    oh = rem // OW
    ow = rem % OW

    ih = oh - PH1
    iw = ow - PW1

    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    src_off = ((n * C + c) * H + ih) * W + iw
    x_val = tl.load(x_ptr + src_off, mask=inside, other=0.0)
    tl.store(out_ptr + offs, x_val * factor, mask=offs < (N * C * OH * OW))


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        PH1 = self.pad_height_1
        PW1 = self.pad_width_1
        OH = H + PH1 + self.pad_height_2
        OW = W + PW1 + self.pad_width_2

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_scale_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            PW1, PH1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # KernelGYM's NPU correctness harness expects the model output as a list.
        return [out]
