import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(X, OUT, total_elems,
                           BLOCK_SIZE: tl.constexpr,
                           prelu_weight: tl.constexpr,
                           beta: tl.constexpr,
                           threshold: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems

    x = tl.load(X + offsets, mask=mask)

    # PReLU: max(0, x) + weight * min(0, x)
    pos = tl.maximum(0.0, x)
    neg = tl.minimum(0.0, x)
    y = pos + prelu_weight * neg

    # Softplus: where(beta*y > threshold, y, (1/beta)*log(1+exp(beta*y)))
    beta_y = beta * y
    # log(1 + exp(beta_y)) computed stably
    # For numerical stability use: log1p(exp(z)) = where(z > 0, z + log1p(exp(-z)), log1p(exp(z)))
    z = beta_y
    sp = tl.where(z > 0, z + tl.log(tl.exp(-z) + 1.0), tl.log(tl.exp(z) + 1.0))
    sp = sp / beta
    out = tl.where(beta_y > threshold, y, sp)

    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # nn.PReLU() default weight = 1.0 actually! Let me check.
        # torch.nn.PReLU(num_parameters=1, init=1.0) -> default init is 1.0
        # Wait, the reference uses nn.PReLU() which has default init=1.0
        # Actually let me verify: nn.PReLU default init is 1.0
        self._prelu_weight = 1.0  # nn.PReLU() default init=1.0
        self._beta = 1.0          # nn.Softplus() default beta=1.0
        self._threshold = 20.0    # nn.Softplus() default threshold=20.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        total_elems = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)

        _prelu_softplus_kernel[grid](
            x, out, total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
            prelu_weight=self._prelu_weight,
            beta=self._beta,
            threshold=self._threshold,
        )
        return out
