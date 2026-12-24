import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, IC, OC, W, K, P,
    BLOCK_IC: tl.constexpr, BLOCK_W: tl.constexpr, W_TILES: tl.constexpr,
):
    # one program per output-channel; oc is fixed for this program.
    # Only same-rank ops and full-dense (non-broadcast) indices are used.
    oc = tl.program_id(0)

    i = tl.arange(0, BLOCK_IC)      # [IC]
    wcol = tl.arange(0, BLOCK_W)    # [BLOCK_W]

    for t in range(W_TILES):
        w = t * BLOCK_W + wcol          # [BLOCK_W]
        wmask = (w < W)                 # [BLOCK_W]

        acc = tl.zeros((1, BLOCK_W), dtype=tl.float32)
        for i0 in range(IC):
            for k2 in range(K):
                src = w + k2 - P                    # zero-padded input index
                valid = wmask & (src >= 0) & (src < W)
                # xv : [1, BLOCK_W]  (x[0, i0, src]); x[b, i0, src] for batch b
                xv = tl.load(x_ptr + i0 * W + src[None, :],
                             mask=valid[None, :], other=0.0)
                xv = tl.erf(xv)
                # wv : [IC, BLOCK_W]  (weight[oc, i0, k2] broadcast over oc-free rows)
                wv = tl.load(w_ptr + oc * IC * K + i[:, None] * K + k2)

                # tl.dot([1, IC], [IC, BLOCK_W]) -> [1, BLOCK_W]
                acc = tl.dot(xv, wv, acc)

        biasv = tl.load(bias_ptr + oc)  # scalar
        acc += biasv

        for bb in range(B):
            o = out_ptr + bb * OC * W + oc * W + w
            tl.store(o, acc[0, :], mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, W = x.shape[0], x.shape[1], x.shape[2]
        OC = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        P = self.conv1d.padding[0]

        out = torch.empty_like(x)  # (B, OC, W) float32
        w2 = self.conv1d.weight  # (OC, IC, K) contiguous

        BLOCK_IC = IC
        BLOCK_W = 64
        W_TILES = (W + BLOCK_W - 1) // BLOCK_W
        grid = (OC,)
        _erf_conv1d_bias_kernel[grid](
            x, w2, self.bias, out,
            B, IC, OC, W, K, P,
            BLOCK_IC=BLOCK_IC, BLOCK_W=BLOCK_W, W_TILES=W_TILES,
        )
        return out
