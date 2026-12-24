import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(
    Xp,
    Op,
    M,            # batch_size (rows)
    N,            # num_features (cols), assumed multiple of BLOCK_N handled by mask
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = Xp + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask)

    # Numerically stable logsumexp along the feature axis.
    x_max = tl.max(x, 0)
    # exp(x - max); masked lanes contribute 0 to the sum.
    exp_term = tl.exp(x - x_max)
    exp_term = tl.where(mask, exp_term, 0.0)
    sum_exp = tl.sum(exp_term, 0)
    logsumexp = x_max + tl.log(sum_exp)

    # log_softmax value per element: x - logsumexp
    ls = x - logsumexp
    # masked lanes must not affect product -> set to identity 1.0
    ls = tl.where(mask, ls, 1.0)

    prod_val = tl.prod(ls, 0)

    Opb = Op + row
    tl.store(Opb, prod_val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]

        BLOCK_N = triton.next_power_of_2(max(1, N))

        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        _logsoftmax_prod_kernel[(M,)](
            x,
            out,
            M,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out
