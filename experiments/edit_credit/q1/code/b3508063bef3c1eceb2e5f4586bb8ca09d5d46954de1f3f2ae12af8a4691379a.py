import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, OUT, C, H, W, OH, OW):
    pid = tl.program_id(0)
    oh = pid // OW
    ow = pid % OW
    c = (pid // (OH * OW)) % C
    n = pid // (C * OH * OW)

    ih = oh * 2
    iw = ow * 2
    plane = (n * C + c) * H * W

    m00 = tl.load(X + plane + ih * W + iw)
    m01 = tl.load(X + plane + ih * W + (iw + 1))
    m10 = tl.load(X + plane + (ih + 1) * W + iw)
    m11 = tl.load(X + plane + (ih + 1) * W + (iw + 1))

    val = tl.maximum(tl.maximum(m00, m01), tl.maximum(m10, m11))
    tl.store(OUT + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total = N * C * OH * OW
        _maxpool2d_kernel[(total,)](x, out, C, H, W, OH, OW)
        return out
