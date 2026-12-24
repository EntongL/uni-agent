import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    input_ptr, target_ptr, max_out_ptr, rowsum_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    # One program per row m. Loads the row of `input` and `target`
    # (K contiguous elements, masked to K) and computes:
    #   per-row max of input along the reduction dim  -> max_out[m]
    #   KLDivLoss row contribution sum_k target*(log(target)-input) -> rowsum[m]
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
    tl.store(rowsum_ptr + m, tl.sum(contrib, 0))


@triton.jit
def _reduce_scalar_kernel(
    rowsum_ptr, out_ptr,
    M,
    MODE: tl.constexpr,  # 0=sum, 1=mean, 2=batchmean
    BLOCK: tl.constexpr,
):
    # Single program reduces the M per-row contributions into one scalar.
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    v = tl.load(rowsum_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(v, 0)
    if MODE == 0:      # sum
        r = s
    elif MODE == 1:    # mean
        r = s / (M * M)
    else:              # batchmean
        r = s / M
    tl.store(out_ptr, r)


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
        rowsum = torch.empty((M,), device=input.device, dtype=input.dtype)
        _kl_div_loss_kernel[(M,)](
            input, target, max_values, rowsum,
            K,
            BLOCK_K=BLOCK_K,
        )

        if self.reduction == "mean":
            mode = 1
        elif self.reduction == "batchmean":
            mode = 2
        else:  # "sum"
            mode = 0

        loss = torch.empty((), device=input.device, dtype=input.dtype)
        _reduce_scalar_kernel[(1,)](
            rowsum, loss, M,
            MODE=mode,
            BLOCK=triton.next_power_of_2(M),
        )

        return max_values, loss
