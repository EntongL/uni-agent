import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_relu_kernel(
    X, OUT,
    N, C, H, W, OH, OW,
    sxn, sxc, sxh, sxw,
    son, soc, soh, sow,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    ih0 = (oh * H) // OH
    ih1 = ((oh + 1) * H) // OH
    iw0 = (ow * W) // OW
    iw1 = ((ow + 1) * W) // OW

    rh = ih1 - ih0
    rw = iw1 - iw0

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    x_base = X + n * sxn + c * sxc
    for bh in tl.range(0, tl.cdiv(rh, BLOCK_H)):
        hidx = ih0 + bh * BLOCK_H + tl.arange(0, BLOCK_H)
        hmask = hidx < ih1
        for bw in tl.range(0, tl.cdiv(rw, BLOCK_W)):
            widx = iw0 + bw * BLOCK_W + tl.arange(0, BLOCK_W)
            wmask = widx < iw1
            ptrs = x_base + hidx[:, None] * sxh + widx[None, :] * sxw
            mask = hmask[:, None] & wmask[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            acc += vals

    cnt = rh * rw
    mean = tl.sum(acc) / cnt
    val = tl.maximum(mean, 0.0)
    out_ptr = OUT + n * son + c * soc + oh * soh + ow * sow
    tl.store(out_ptr, val)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = self.oh
        OW = self.ow
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        sxn, sxc, sxh, sxw = x.stride()
        son, soc, soh, sow = out.stride()
        total = N * C * OH * OW
        _adaptive_avgpool_relu_kernel[(total,)](
            x, out, N, C, H, W, OH, OW,
            sxn, sxc, sxh, sxw,
            son, soc, soh, sow,
            BLOCK_H=16, BLOCK_W=16,
        )
        return out
