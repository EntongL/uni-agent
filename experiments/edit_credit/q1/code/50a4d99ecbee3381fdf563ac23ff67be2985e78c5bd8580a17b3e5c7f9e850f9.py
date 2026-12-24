import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.nn.SELU scale (alpha + 1). SELU(y) reduces to scale*y when y > 0,
# which is always true here because y = Softplus(x) = log1p(exp(x)) > 0.
SELU_SCALE = tl.constexpr(1.0507009873554804934193349852946)


@triton.jit
def _softplus_selu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Softplus(x) = log1p(exp(x)) = x + log1p(exp(-x))
    # log1p(exp(-x)) computed as log(1 + exp(-x)); stable for the positive
    # region where 1 + exp(-x) in [1, 2] is representable accurately.
    softplus = x + tl.log(1.0 + tl.exp(-x))

    # SELU(softplus) = scale * softplus   (softplus > 0 always)
    out = SELU_SCALE * softplus

    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2 = x.view(-1, self.input_features)
        out = torch.empty_like(x2)
        n_elements = x2.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
