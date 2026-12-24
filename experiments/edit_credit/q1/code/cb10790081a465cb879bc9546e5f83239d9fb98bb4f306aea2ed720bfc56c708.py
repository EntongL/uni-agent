import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    total_out,
    C,
    H,
    W,
    pH,
    pW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for base in range(pid, total_out, tl.num_programs(0)):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_out
        # flat index in output tensor (N, C, H+2p, W+2p)
        w = idx % pW
        tmp = idx // pW
        h = tmp % pH
        tmp = tmp // pH
        c = tmp % C
        n = tmp // C

        src_w = w - pW
        src_h = h - pH
        inside = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

        # clamp negative coords to 0 so masked-off lanes never underflow the
        # pointer offset (integer division of negatives floors to large values).
        sw = tl.where(inside, src_w, 0)
        sh = tl.where(inside, src_h, 0)
        x_flat = ((n * C + c) * H + sh) * W + sw
        x = tl.load(x_ptr + x_flat, mask=mask & inside, other=0.0)
        x = tl.maximum(x, 0.0)
        x = tl.where(inside, x, 0.0)
        tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size
        self.in_features = in_features

    def forward(self, x):
        N, C, H, W = x.shape
        p = self.padding_size
        pH = H + 2 * p
        pW = W + 2 * p
        out = torch.empty((N, C, pH, pW), dtype=x.dtype, device=x.device)
        total_out = N * C * pH * pW
        BLOCK = 256
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            total_out,
            C,
            H,
            W,
            pH,
            pW,
            BLOCK=BLOCK,
        )
        return out
