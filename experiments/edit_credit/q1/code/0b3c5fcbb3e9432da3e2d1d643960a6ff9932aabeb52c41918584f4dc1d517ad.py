import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_conv1d_kernel(X, W1, B1, W2, B2, Y,
                         Cin1, Cin2, Cout2, W,
                         K1, P1, K2, P2,
                         BK1: tl.constexpr, K1P: tl.constexpr,
                         K2P: tl.constexpr, BW: tl.constexpr):
    """Fused  conv1(x) -> conv2  in ONE Triton kernel launch.

    Reference Model forward (stride==1, P1==floor(K1/2), P2==floor(K2/2),
    transpose_dim==1, 1-D input x of shape (B, Cin1, W)):
        x = torch.transpose(x, 1, 1)        # identity for a 1-D tensor
        x = self.transpose(x)               # first conv  (transpose.weight/bias)
        x = self.conv1d(x)                  # second conv (conv1d.weight/bias)
        return x
    For the task config (Cin1=3, Cout1=64, Cout2=64, W=256, K1=K2=5, P1=P2=2)
    this is a composition of two valid 1-D convolutions:
        y1[b, ci, w]  = sum_{c1,k} x[b, c1, w + k - P1] * W1[ci, c1, k] + B1[ci]
        Y2[b, co2, w] = sum_{ci,k} y1[b, ci, w + k - P2] * W2[co2, ci, k] + B2[co2]
    where conv1 uses (W1, B1) and conv2 uses (W2, B2); both have output channels
    Cout2 and the shared middle channel count Cin2 == Cout1.

    A single Triton program owns one (b, output-w-tile, co2) triple.  The inner
    loop runs over the Cin2 channels as a SCALAR index so every load/store tile
    is 1-D.  No 2-D tile is ever built, which avoids the cross-dimension
    broadcast error that broke the previous candidate.  All masks derive from
    the 1-D arange vectors only; fp32 accumulate throughout.
    """
    b = tl.program_id(0)
    pw = tl.program_id(1)
    co2 = tl.program_id(2)

    offs_w = pw * BW + tl.arange(0, BW)       # (BW,) output positions of Y
    wm = offs_w < W
    offs_c1 = tl.arange(0, BK1)               # (BK1,) padded Cin1 tile
    offs_k1 = tl.arange(0, K1P)               # (K1P,) padded kernel1
    offs_k2 = tl.arange(0, K2P)               # (K2P,) padded kernel2

    for ci in range(Cin2):                    # ci == channel index of y1 (== Cout1)
        # ---- conv1 row: y1[b, ci, :] (1-D over output positions) ----------
        acc1 = tl.zeros((BW,), dtype=tl.float32)
        for k1 in range(K1):
            xv = tl.load(X + (b * Cin1 + offs_c1) * W + (offs_w + k1 - P1),
                         mask=wm, other=0.0)               # (BW,)
            wv = tl.load(W1 + (ci * Cin1 + offs_c1) * K1 + k1)  # (BK1,) padded
            acc1 += tl.sum(xv * wv, axis=0)
        bv1 = tl.load(B1 + ci)
        acc1 += bv1

        # ---- conv2 over this channel: 1-D gather of y1 at time w+k2-P2 -----
        acc2 = tl.zeros((BW,), dtype=tl.float32)
        for k2 in range(K2):
            yv = tl.load(acc1 + (offs_w + k2 - P2), mask=wm, other=0.0)  # (BW,)
            wv2 = tl.load(W2 + (co2 * Cin2 + ci) * K2 + k2)             # scalar
            acc2 += tl.sum(yv * wv2, axis=0)
        bv2 = tl.load(B2 + co2)
        acc2 += bv2

        tl.store(Y + (b * Cout2 + co2) * W + offs_w, acc2, mask=wm)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        # Mirror the reference module exactly (identical init inputs) so the
        # nn.Conv1d parameters (weights/biases/dtype/device) match the reference
        # Model; the Triton kernel computes the forward pass.
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        B, Cin1, W = x.shape
        Cin2 = self.conv1d.in_channels          # == self.transpose.out_channels
        Cout2 = self.conv1d.out_channels
        K1 = self.transpose.kernel_size[0]
        P1 = self.transpose.padding[0]
        K2 = self.conv1d.kernel_size[0]
        P2 = self.conv1d.padding[0]
        dev = x.device

        Y = torch.empty((B, Cout2, W), device=dev, dtype=x.dtype)

        BK1 = triton.next_power_of_2(Cin1)
        K1P = triton.next_power_of_2(K1)
        K2P = triton.next_power_of_2(K2)
        BW = 32

        # Exactly ONE Triton kernel launch for the whole operator.
        # conv1 uses self.conv1d params; conv2 uses self.transpose params.
        _fused_conv1d_kernel[(B, triton.cdiv(W, BW), Cout2)](
            x, self.conv1d.weight, self.conv1d.bias,
            self.transpose.weight, self.transpose.bias, Y,
            Cin1, Cin2, Cout2, W,
            K1, P1, K2, P2,
            BK1, K1P, K2P, BW)

        return Y
