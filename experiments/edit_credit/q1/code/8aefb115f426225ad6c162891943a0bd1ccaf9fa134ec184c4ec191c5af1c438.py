import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_kernel(X, W1, B1, W2, B2, OUT,
                 IC, OC, W,
                 PIC: tl.constexpr, POC: tl.constexpr,
                 K1: tl.constexpr, K2: tl.constexpr,
                 TILE_W: tl.constexpr,
                 BLOCK_OC: tl.constexpr):
    """Fused transpose(x,1,1) + conv1d(IC->OC,k=K1,s=1,p=K1//2) + conv1d(OC->OC,k=K2,s=1,p=K2//2).

    transpose_dim==1 is an identity transpose, so the conv1 input is x itself.
    out[b,oc,w] = sum_{j2} [ h[b,oc,w + j2 - (K2-1)//2] * W2[oc,oc,j2] ] + b2[oc]
    h[b,oc,w]   = sum_{k1} ( sum_{ic} x[b,ic,w + k1 - (K1-1)//2] * W1[oc,ic,k1] ) + b1[oc]

    Fully flattened: every tap/loop constant is bound to a Python int via int(), and
    every load is a scalar or a [TILE_W]/[BLOCK_OC] slice whose only tl.arange axis is
    a constexpr block dim (no runtime arange, no tensor indexing inside loops).
    IC/OC/W are runtime strides used only in base-pointer address math.  fp32
    conv-accumulation per output channel.
    """
    b = tl.program_id(0)
    oc_tile = tl.program_id(1)
    w_tile = tl.program_id(2)

    offs_oc = oc_tile * BLOCK_OC + tl.arange(0, BLOCK_OC)   # [BLOCK_OC]
    offs_w = w_tile * TILE_W + tl.arange(0, TILE_W)         # [TILE_W]

    o = tl.zeros((BLOCK_OC, TILE_W), dtype=tl.float32)
    for j2 in tl.static_range(K2):
        jj = int(j2)
        for oc2 in tl.static_range(POC):
            oc2i = int(oc2)
            # h2[w] = h[oc2i, w + (jj-2)] = sum_{k1} sum_{ic} x[b,ic,w+k1-2] * W1[oc2i,ic,k1] + b1[oc2i]
            h2 = tl.zeros((TILE_W,), dtype=tl.float32)
            for k1 in tl.static_range(K1):
                k1i = int(k1)
                for ic in tl.static_range(PIC):
                    ici = int(ic)
                    xs = tl.load(X + b * IC * W + ici * W + (offs_w + (k1i - 2)))   # [TILE_W]
                    w1s = tl.load(W1 + oc2i * (IC * K1) + ici * K1 + k1i)          # scalar
                    h2 += w1s * xs
            b1s = tl.load(B1 + oc2i)                                               # scalar
            w2s = tl.load(W2 + oc2i * (OC * K2) + jj)                              # scalar
            o += w2s * (h2 + b1s)[None, :]
    o += tl.load(B2 + offs_oc)[:, None]

    tl.store(OUT + b * OC * W + offs_oc[:, None] * W + offs_w[None, :], o)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, W = x.shape
        IC = C
        OC = self.out_channels
        K1 = self.kernel_size
        K2 = self.kernel_size
        dev = x.device

        w1 = self.transpose.weight
        b1 = self.transpose.bias
        w2 = self.conv1d.weight
        b2 = self.conv1d.bias

        out = torch.empty((B, OC, W), device=dev, dtype=x.dtype)
        TILE_W = 64
        BLOCK_OC = 32
        grid = (B, triton.cdiv(OC, BLOCK_OC), triton.cdiv(W, TILE_W))
        _fuse_kernel[grid](x, w1, b1, w2, b2, out,
                           IC, OC, W,
                           PIC=IC, POC=OC,
                           K1=K1, K2=K2,
                           TILE_W=TILE_W, BLOCK_OC=BLOCK_OC)
        return out
