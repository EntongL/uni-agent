import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, Out, M, H, Ws, BLOCK_SIZE: tl.constexpr):
    # Packed index off = ((c*H + h)*W + w);  c = off // (H*Ws);  off < M.
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = off % Ws
    m = (off - r) // Ws
    c = m // H
    mask = off < M
    xv = tl.load(X + off, mask=mask)
    # tanh via stable exponentials: (1 - e^{-2x}) / (1 + e^{-2x})
    e = tl.exp(-2.0 * xv)
    th = (1.0 - e) / (1.0 + e)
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
        w = self.prelu.weight.detach()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](x, w, out, M, H, Ws, BLOCK_SIZE)
        return out
