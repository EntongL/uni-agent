import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


@triton.jit
def _tanh_prelu_kernel(X, W, Out, M, H, Ws, BLOCK_SIZE: tl.constexpr):
    # Flat index off = ((c*H + h)*W + w).  Channel c = off // (H*Ws).
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < M
    m = (off - (off % Ws)) // Ws
    c = m // H
    xv = tl.load(X + off, mask=mask)
    # fp32 tanh via libdevice (fp16 tanh would lose precision).
    th = libdevice.tanh(xv)
    wv = tl.load(W + c, mask=mask, other=1.0)
    yv = tl.where(th > 0, th, wv * th)
    tl.store(Out + off, yv, mask=mask)


class ModelNew(nn.Module):
    """tanh(x) followed by per-channel PReLU, computed in a Triton kernel."""

    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        C = x.shape[1]
        H = x.shape[2]
        Ws = x.shape[3]
        M = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](x, self.prelu.weight, out, M, H, Ws, BLOCK_SIZE)
        return out
