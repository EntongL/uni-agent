import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    input_ptr, target_ptr, max_out_ptr, loss_ptr,
    K, M,
    DIVISOR,
    BLOCK_K: tl.constexpr,
):
    # Single fused kernel, one program per row m.
    #   per-row max of input along the reduction dim  -> max_out[m]
    #   KLDivLoss row contribution sum_k target*(log(target)-input)
    #     is atomically accumulated (scaled by 1/DIVISOR) into loss_ptr so the
    #     final reduced scalar needs no second launch.
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    base = m * K + offs

    x = tl.load(input_ptr + base, mask=mask, other=float("-inf"))
    t = tl.load(target_ptr + base, mask=mask, other=1.0)

    mx = tl.max(x, 0)
    tl.store(max_out_ptr + m, mx)

    # Masked positions must contribute exactly 0.0. Loading t with other=1.0
    # keeps log(t) finite there; tl.where then zeroes the masked contribution
    # so no 0*inf -> NaN leaks into the row sum.
    contrib = tl.where(mask, t * (tl.log(t) - x), 0.0)
    rowsum = tl.sum(contrib, 0)
    tl.atomic_add(loss_ptr, rowsum / DIVISOR)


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

        # nn.KLDivLoss reduction scaling applied per-row so a single atomic
        # accumulation yields the final reduced scalar:
        #   sum       -> total            (divisor 1)
        #   mean      -> total / (M*K)    (divisor M*K)
        #   batchmean -> total / M        (divisor M)
        if self.reduction == "mean":
            divisor = float(M * K)
        elif self.reduction == "batchmean":
            divisor = float(M)
        else:  # "sum"
            divisor = 1.0

        max_values = torch.empty((M,), device=input.device, dtype=input.dtype)
        loss = torch.zeros((), device=input.device, dtype=input.dtype)
        _kl_div_loss_kernel[(M,)](
            input, target, max_values, loss,
            K, M,
            divisor,
            BLOCK_K=BLOCK_K,
        )

        return max_values, loss
