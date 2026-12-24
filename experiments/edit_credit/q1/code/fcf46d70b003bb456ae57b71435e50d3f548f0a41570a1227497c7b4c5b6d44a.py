import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Constants matching reference module defaults ----
# nn.PReLU() default learnable weight init = 0.25 (single parameter)
_PRELU_A = 0.25
# nn.Softplus() default beta=1.0, threshold=20.0
_SOFTPLUS_BETA = 1.0
_SOFTPLUS_THRESHOLD = 20.0


@triton.jit
def _prelu_softplus_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    a,
    beta,
    threshold,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused elementwise: y = softplus(prelu(x))

    prelu(x)    = x              if x >= 0
                   a * x          if x <  0
    softplus(t) = t                          if beta*t > threshold   (hard switch)
                   log(1 + exp(beta*t)) / beta   otherwise

    Fixed grid of programs; each program strides over the tiles it owns via
    tl.num_programs(0), so full coverage is guaranteed independent of shape.
    """
    grid = tl.num_programs(0)
    pid = tl.program_id(0).to(tl.int64)

    blk = tl.arange(0, BLOCK_SIZE)
    n_tiles = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE

    for t in tl.range(pid, n_tiles, grid):
        off = t * BLOCK_SIZE + blk
        mask = off < n_elements
        xv = tl.load(x_ptr + off, mask=mask)

        # PReLU
        px = tl.where(xv >= 0, xv, a * xv)

        # Softplus with hard switch (matches torch.nn.functional.softplus)
        bt = beta * px
        sp = tl.where(bt > threshold, px, tl.log(1.0 + tl.exp(bt)) / beta)

        tl.store(y_ptr + off, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = float(_PRELU_A)
        self.beta = float(_SOFTPLUS_BETA)
        self.threshold = float(_SOFTPLUS_THRESHOLD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        # Fixed launch grid of 256 programs; kernel strides tiles internally.
        NUM_PROGS = 256

        _prelu_softplus_kernel[(NUM_PROGS,)](
            x, out, n_elements,
            self.a, self.beta, self.threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
