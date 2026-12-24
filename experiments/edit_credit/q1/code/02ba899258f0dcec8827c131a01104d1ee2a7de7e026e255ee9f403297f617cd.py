import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    H, W, OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # input index ranges for each output cell (adaptive avg pool mapping)
    ih0 = (oh * H) // OH
    ih1 = ((oh + 1) * H) // OH
    iw0 = (ow * W) // OW
    iw1 = ((ow + 1) * W) // OW

    base = x_ptr + pid_n * H * W + pid_c * H
    obase = out_ptr + pid_n * OH * OW + pid_c * OH

    # r in [0, max_pool_h), c in [0, max_pool_w)
    max_ph = tl.max(ih1 - ih0, 0)
    max_pw = tl.max(iw1 - iw0, 0)

    r = tl.arange(0, BLOCK_H)  # reused dim for pool rows
    c = tl.arange(0, BLOCK_W)  # reused dim for pool cols

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for pr in range(0, max_ph):
        # input row = ih0 + pr
        rvalid = (pr < (ih1 - ih0))
        irow = ih0 + pr
        for pc in range(0, max_pw):
            cvalid = (pc < (iw1 - iw0))
            icol = iw0 + pc
            val = tl.load(base + irow[:, None] * W + icol[None, :],
                          mask=(rvalid[:, None] & cvalid[None, :]), other=0.0)
            acc += val
            cnt += (rvalid[:, None] & cvalid[None, :]).to(x_ptr.dtype.element_ty)

    res = acc / cnt
    res = tl.sigmoid(res)

    mask = (oh[:, None] < OH) & (ow[None, :] < OW)
    tl.store(obase + oh[:, None] * OW + ow[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        OH = OW = self.out_features
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, C, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _adaptive_avgpool2d_sigmoid_kernel[grid](
            x, out, H, W, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
