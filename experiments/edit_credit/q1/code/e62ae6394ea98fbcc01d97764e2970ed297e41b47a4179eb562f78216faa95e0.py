import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    total_out,
    x_offset,
    C,
    H,
    W,
    pC,
    pH,
    pW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for base in range(pid, total_out, tl.num_programs(0)):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_out
        # flat index in output tensor (N, C+2pC, H+2pH, W+2pW)
        w = idx % pW
        tmp = idx // pW
        h = tmp % pH
        tmp = tmp // pH
        c = tmp % pC
        n = tmp // pC

        src_w = w - pW
        src_h = h - pH
        src_c = c - pC
        inside = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H) & (src_c >= 0) & (src_c < C)

        # flat index in input (N, C, H, W)
        x_flat = ((n * C + src_c) * H + src_h) * W + src_w
        x_flat = tl.where(inside, x_flat, 0)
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
        pC = C + 2 * p
        pH = H + 2 * p
        pW = W + 2 * p
        out = torch.empty((N, pC, pH, pW), dtype=x.dtype, device=x.device)
        total_out = N * pC * pH * pW
        BLOCK = 256
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            total_out,
            p,
            C,
            H,
            W,
            pC,
            pH,
            pW,
            BLOCK=BLOCK,
        )
        return out
