import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask).to(tl.float32)
    # Replicate torch's CUDA sigmoid (SigmoidForward.cu) in fp32:
    #   sigmoid(x) = (x >= 0) ? 1/(1+exp(-x)) : exp(x)/(1+exp(x))
    # This keeps the boundary elementwise bit-identical to torch, so the
    # subsequent >= 0.5 comparison matches torch.ge(sigmoid(x), 0.5).
    pos = xf >= 0.0
    neg_exp = tl.exp(-xf)
    pos_sig = 1.0 / (1.0 + neg_exp)
    posx = tl.exp(xf)
    neg_sig = posx / (1.0 + posx)
    sig = tl.where(pos, pos_sig, neg_sig)
    res = (sig >= 0.5).to(tl.int8)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
