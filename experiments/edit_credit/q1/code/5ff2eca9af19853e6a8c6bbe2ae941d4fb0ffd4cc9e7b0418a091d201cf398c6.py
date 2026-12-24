import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus with default nn.Softplus(beta=1.0, threshold=20.0)
    # out = (1/beta) * log(1 + exp(beta*x)), replaced by x where beta*x > threshold
    beta = 1.0
    threshold = 20.0
    bx = beta * x
    # log1p(exp(bx)) numerically stable without tl.log1p:
    #   bx > 0  -> bx + log(1 + exp(-bx))
    #   else    -> log(1 + exp(bx))
    log1pexp = tl.where(bx > 0.0, bx + tl.log(1.0 + tl.exp(-bx)), tl.log(1.0 + tl.exp(bx)))
    sp = (1.0 / beta) * log1pexp
    sp = tl.where(bx > threshold, x, sp)

    # SELU: scale * max(x, 0) + scale*alpha*(exp(x) - 1)
    scale = 1.0507009873554804934193349852946
    alpha = 1.0507009873554804934193349852946
    res = tl.where(sp >= 0.0, scale * sp, scale * alpha * (tl.exp(sp) - 1.0))

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        flat = x.reshape(-1)
        N = flat.numel()
        out = torch.empty_like(flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
