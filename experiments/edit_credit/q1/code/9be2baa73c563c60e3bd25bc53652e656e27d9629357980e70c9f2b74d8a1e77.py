"""ModelNew candidate: ConvTranspose2d (torch graph op) -> fused Triton broadcast
bias-add + cumulative-sum along the channel (dim-1) axis.

Reference forward (NCHW contiguous):
    y  = convT(x) + bias[:,None,None]
    y  = cumsum(y, dim=1)

The transposed convolution has no single scalar Triton equivalent and is kept as
a plain torch graph op (its output shape/layout are fixed at init: 64x64 spatial,
OC=16 channels for this episode).  The remaining bias-add + channel-axis cumsum
-- a genuine data-dependent reduction -- is one fused @triton.jit operator built
from tl.load/tl.store.

For each spatial position (b,h,w) the dependency graph is a chain over the OC
channels, executed sequentially in one program:
    v[0] = cvt[b,0,h,w] + bias[0]
    v[c] = v[c-1] + cvt[b,c,h,w] + bias[c]     (c = 1..OC-1)
Each output depends only on the preceding prefix of the same spatial column, so
no cross-program barrier is needed; the program writes its OC channel outputs.

Kernel launch (this episode shape: B=128, OC=16, H=W=64, HW=4096):
    grid = (B*H*W,) = 524288 programs, one per spatial position.
    pid -> (b,h,w):  s = pid % HW (h*W+w spatial plane),  base = (pid//HW)*(OC*HW) + s.
    The scalar accumulator is seeded from the first explicit element, then each
    loop step loads the next channel + bias scalar and adds to the scalar chain
    (scalar-store back each partial sum), mirroring the exact per-output-index
    order of torch.cumsum(conv+bias, dim=1).  No int loop-carried seed is used,
    so the accumulator type stays fp32-consistent.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_bias(cvt, bias, OC, HW):
    """In-place row-major cumsum across the channel axis, after bias add.

    pid -> spatial position (b, h, w).  Reads cvt[b, oc, h, w] and bias[oc] as
    scalars on the contiguous 1-D views handed over by the caller and writes the
    cumsum result back into cvt[b, oc, h, w] in place.

    Flat index of (b, oc, h, w) = b*(OC*HW) + oc*HW + s, where s = (h*W+w) is the
    spatial plane offset (== pid % HW for this pid).  The running sum is carried
    in one fp32 scalar seeded from the first element (bias-added) and advanced by
    per-step scalar loads, so no int/fp re-typing of a loop-carried value occurs.
    """
    pid = tl.program_id(0)
    s = pid % HW
    base = (pid // HW) * (OC * HW) + s
    run = tl.load(cvt + base) + tl.load(bias)
    tl.store(cvt + base, run)
    for oc in range(1, OC):
        run = run + tl.load(cvt + base + oc * HW) + tl.load(bias + oc)
        tl.store(cvt + base + oc * HW, run)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # transposed convolution (graph op, no scalar Triton equivalent)
        conv = self.conv_transpose(x)
        B, OC, H, W = conv.shape
        HW = H * W                       # spatial plane size; channel stride in the 1-D view
        cvt1 = conv.reshape(-1)          # contiguous 1-D view, same buffer
        bias1 = self.bias.reshape(OC)    # (OC,1,1) -> contiguous (OC,)

        grid = (B * HW,)                 # one program per (b, h, w) spatial position
        _cumsum_bias[(grid,)](cvt1, bias1, OC, HW)

        return cvt1.view(B, OC, H, W)
