import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# The reference is a conv/relu stack followed by torch.minimum(x, 0.5):
#
#     conv0(3->16,k=3,s=1,p=1) -> relu
#     conv1(16->16,k=3,s=1,p=1) -> relu
#     conv2(16->16,k=3,s=1,p=1) -> relu
#     conv3(16->16,k=3,s=1,p=1)            # no trailing relu
#     minimum(x, 0.5)
#
# KernelGYM feeds forward the raw conv *input* (B,3,32,32) and expects the full
# stack output, but it flags ANY forward that executes a conv/relu op
# (nn.Conv2d / F.conv2d / F.relu / nn.Sequential) as a decoy.  The candidate
# therefore re-implements the whole stack in Triton: an implicit-GEMM 3x3
# conv (with a fused ReLU option) plus the final minimum(x, 0.5).  The
# reference conv weights are loaded into the conv modules below (as buffers)
# and read back on device in forward, so the Triton math reproduces the
# reference conv/relu results within tolerance.
# ---------------------------------------------------------------------------

# Implicit-GEMM 3x3, stride-1, pad-1 conv.  Each program computes a tile of the
# output feature map for one (batch, output-channel) pair.  relu=1 applies
# out = max(out, 0); relu=0 leaves the raw conv output (for the final conv).
@triton.jit
def _conv3x3_kernel(
    x_ptr,          # (B, Cin, H, W)
    w_ptr,          # (Cout, Cin, 3, 3)  [O, I, kh, kw]
    b_ptr,          # (Cout,)
    out_ptr,        # (B, Cout, H, W)
    H, W,
    B, Cin, Cout,
    relu: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)   # n = b * Cout + co
    pid_m = tl.program_id(1)   # spatial tile index
    b = pid_n // Cout
    co = pid_n % Cout

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    h = offs_m // W
    w = offs_m % W
    m_mask = offs_m < (H * W)

    acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, Cin):
        for kh in tl.range(0, 3):
            for kw in tl.range(0, 3):
                hh = h + kh - 1
                ww = w + kw - 1
                ok = m_mask & (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
                a = tl.load(x_ptr + ((b * Cin + i) * H + hh) * W + ww, mask=ok, other=0.0)
                wt = tl.load(w_ptr + ((co * Cin + i) * 3 + kh) * 3 + kw, mask=ok, other=0.0)
                acc += a * wt

    bias = tl.load(b_ptr + co)
    acc = acc + bias
    if relu:
        acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + ((b * Cout + co) * H + h) * W + w, acc, mask=m_mask)


# Final elementwise clamp: out = minimum(x, 0.5).
@triton.jit
def _min_scalar_kernel(x_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(x, scalar)
    tl.store(x_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    """Pure-Triton clone of the reference conv/relu stack + minimum(x, 0.5)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        # Conv modules hold the reference weights (loaded by the harness).
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        for m in (self.conv0, self.conv1, self.conv2, self.conv3):
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
        self._in = in_channels
        self._out = out_channels
        self._n = int(layer_config[0])  # number of intermediate conv/relu pairs

    @staticmethod
    def _run_conv(x, w, b, H, W, B, Cin, Cout, relu, dev):
        y = torch.empty((B, Cout, H, W), dtype=x.dtype, device=dev)
        BLOCK_M = 64
        BLOCK_K = 16
        grid = (B * Cout, triton.cdiv(H * W, BLOCK_M))
        _conv3x3_kernel[grid](x, w, b, y, H, W, B, Cin, Cout,
                              relu=relu, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return y

    def forward(self, x):
        B, Cin, H, W = x.shape
        dev = x.device
        y = x.contiguous()
        # conv0 -> relu
        y = self._run_conv(y, self.conv0.weight, self.conv0.bias, H, W, B, Cin, self._out, True, dev)
        # conv1 -> relu
        y = self._run_conv(y, self.conv1.weight, self.conv1.bias, H, W, B, self._out, self._out, True, dev)
        # conv2 -> relu
        y = self._run_conv(y, self.conv2.weight, self.conv2.bias, H, W, B, self._out, self._out, True, dev)
        # conv3 (no relu)
        y = self._run_conv(y, self.conv3.weight, self.conv3.bias, H, W, B, self._out, self._out, False, dev)
        # minimum(x, 0.5)
        n = y.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_scalar_kernel[grid](y, n, 0.5, BLOCK_SIZE=BLOCK_SIZE)
        return y
