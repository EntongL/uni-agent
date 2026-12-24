import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    threshold = 20.0

    base = tl.program_id(0) * BLOCK_SIZE
    nprogs = NUM_PROGS

    for start in tl.range(base, n_elements, nprogs * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)

        # Softplus(x) = log1p(exp(x)) = log(exp(x) + 1), thresholded to 20 for x > 20
        e = tl.exp(x)
        sp = tl.log(e + 1.0)
        sp = tl.where(x > threshold, threshold, sp)

        # SELU(sp) = scale * (max(0, sp) + min(0, alpha * (exp(sp) - 1)))
        pos = tl.maximum(sp, 0.0)
        neg = tl.minimum(0.0, alpha * (tl.exp(sp) - 1.0))
        out = scale * (pos + neg)

        tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2 = x.contiguous().view(-1, self.input_features)
        n_elements = x2.numel()
        y = torch.empty_like(x2)

        BLOCK_SIZE = 256
        NUM_PROGS = 256

        _softplus_selu_kernel[(NUM_PROGS,)](
            x2,
            y,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_PROGS=NUM_PROGS,
        )

        return y
