import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, OUT,
    N, C, H, W,
    OH, OW,
    KS, SS,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused ReLU + AvgPool2d kernel.
    Each program handles one output element (n, c, oh, ow) by loading
    the corresponding KSxKS block from input, applying ReLU, and averaging.
    """
    pid = tl.program_id(0)

    # Decompose pid into (n, c, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # Input spatial dimensions
    ih0 = oh * SS
    iw0 = ow * SS

    # Accumulate sum of ReLU(x) over the KSxKS window
    total = tl.zeros((1,), dtype=X.dtype.element_ty)
    cnt = 0

    for kh in tl.static_range(KS):
        for kw in tl.static_range(KS):
            ih = ih0 + kh
            iw = iw0 + kw
            # Bounds check
            if (ih < H) & (iw < W):
                val = tl.load(X + ((n * C + c) * H + ih) * W + iw)
                val = tl.maximum(val, tl.zeros((1,), dtype=X.dtype.element_ty))
                total += val
                cnt += 1

    result = total / cnt
    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(OUT + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        N, C, H, W = x.shape
        KS = self.kernel_size
        SS = self.stride
        OH = (H - KS) // SS + 1
        OW = (W - KS) // SS + 1

        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        total_elements = N * C * OH * OW
        # Launch one program per output element
        grid = (total_elements,)

        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W,
            OH, OW,
            KS, SS,
            BLOCK_SIZE=1,
        )
        return out
