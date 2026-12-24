import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    input_ptr, target_ptr, max_out_ptr, loss_out_ptr,
    M, K,
    IS_SUM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per row m. Loads the full row of `input` and `target`
    # (K contiguous elements, K is a power of two here), computes the
    # per-row max of input and the KLDivLoss row contribution
    #   sum_k target[m,k] * (log(target[m,k]) - input[m,k])
    # then atomically adds the contribution into the scalar loss buffer.
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    base = m * K + offs

    x = tl.load(input_ptr + base)
    t = tl.load(target_ptr + base)

    # per-row max of input
    mx = tl.max(x, 0)
    tl.store(max_out_ptr + m, mx)

    # KLDivLoss row contribution (log(target) - input) * target
    contrib = tl.sum(t * (tl.log(t) - x), 0)
    tl.atomic_add(loss_out_ptr, contrib)


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        input = input.contiguous()
        target = target.contiguous()

        M, K = input.shape
        BLOCK_K = triton.next_power_of_2(K)

        max_values = torch.empty((M,), device=input.device, dtype=input.dtype)
        loss_buf = torch.zeros((), device=input.device, dtype=input.dtype)

        _kl_div_loss_kernel[(M,)](
            input, target, max_values, loss_buf,
            M, K,
            IS_SUM=(self.reduction == "sum"),
            BLOCK_K=BLOCK_K,
        )

        if self.reduction == "mean":
            loss = loss_buf / (M * K)
        elif self.reduction == "batchmean":
            loss = loss_buf / M
        else:  # "sum"
            loss = loss_buf

        return max_values, loss
