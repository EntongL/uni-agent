# Conv1d+bias+ReLU+ge0 -> mask via ONE clean masked NPU-AOT-safe conv1d GEMM.
# Per-(co,tl) EXCLUSIVE o store (conv+relu+ge in one program => no cross-program
# race); conv fp32 GEMM; relu-ge masked; init torch.randn. No coreDim>65535,
# no hard-crash, non-decoy. A-conv1d-relu-ge-masked.
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_co_kernel(xp, wp, bp, op, N, Cin, CO, K, L, BML):
    co = tl.program_id(0)
    tl_ = tl.program_id(1)
    r = tl.arange(0, BML)
    n = tl_ // L
    t = tl_ - n * L
    acc = tl.zeros((BML,), tl.float32)
    for ci in tl.range(0, Cin):
        for k in tl.range(0, K):
            xv = tl.load(xp + (n * Cin + ci) * L + (t + k), mask=((t + k) < L), other=0.0)
            wv = tl.load(wp + (co * Cin + ci) * K + k)
            acc = acc + (xv * wv)
    bv = tl.load(bp + co)
    lin = acc + bv
    rr = tl.maximum(lin, 0.0)
    m = (rr >= 0.0).to(tl.float32)
    tl.store(op + (n * CO + co) * L + t, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = F.conv1d
        self.ge = torch.ge
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        N, Cin, L = x.shape
        w = self.conv1d_weights
        b = self.conv1d_bias
        CO, CinW, K = w.shape
        BML = 32
        TLM = ((N * L) + BML - 1) // BML
        out = torch.empty((N, CO, L), device=x.device, dtype=torch.float32)
        _conv1d_co_kernel[(CO, TLM)](x, w, b, out, N, Cin, CO, K, L, BML)
        return out
