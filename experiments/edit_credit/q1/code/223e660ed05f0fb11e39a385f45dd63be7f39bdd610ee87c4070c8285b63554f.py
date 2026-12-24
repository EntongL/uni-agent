import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(X, W, OUT, total_elems,
                           BLOCK_SIZE: tl.constexpr,
                           beta: tl.constexpr,
                           threshold: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems

    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W + 0)  # scalar PReLU weight

    # PReLU: max(0, x) + w * min(0, x)
    pos = tl.maximum(0.0, x)
    neg = tl.minimum(0.0, x)
    y = pos + w * neg

    # Softplus: where(beta*y > threshold, y, (1/beta)*log(1+exp(beta*y)))
    beta_y = beta * y
    # numerically stable log(1 + exp(z))
    z = beta_y
    sp = tl.where(z > 0, z + tl.log(tl.exp(-z) + 1.0), tl.log(tl.exp(z) + 1.0))
    sp = sp / beta
    out = tl.where(beta_y > threshold, y, sp)

    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.prelu = nn.PReLU()
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        total_elems = x.numel()
        out = torch.empty_like(x)

        # Extract PReLU weight (scalar parameter)
        w_param = self.prelu.weight  # shape (1,)
        # Ensure it's on the same device and contiguous
        w_flat = w_param.contiguous().flatten()

        beta = self.softplus.beta
        threshold = self.softplus.threshold

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)

        _prelu_softplus_kernel[grid](
            x, w_flat, out, total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
            beta=beta,
            threshold=threshold,
        )
        return out
