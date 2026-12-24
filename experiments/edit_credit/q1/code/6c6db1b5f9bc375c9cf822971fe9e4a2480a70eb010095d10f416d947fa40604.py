import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(
    input_ptr, target_ptr, max_out_ptr, elem_out_ptr,
    M, K,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per row m. Loads the full row of `input` and `target`
    # (K contiguous elements, K is a power of two here) and computes:
    #   per-row max of input along the reduction dim  -> max_out[m]
    #   KLDivLoss elementwise term target*(log(target)-input) -> elem_out[m,k]
    # The scalar loss is reduced over the full elementwise tensor in torch so
    # that its shape/dtype exactly match nn.KLDivLoss (a 0-dim scalar tensor).
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    base = m * K + offs

    x = tl.load(input_ptr + base)
    t = tl.load(target_ptr + base)

    # per-row max of input along the reduction dim
    mx = tl.max(x, 0)
    tl.store(max_out_ptr + m, mx)

    # KLDivLoss elementwise term (log_target=False)
    elem = t * (tl.log(t) - x)
    tl.store(elem_out_ptr + base, elem)


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        input = input.contiguous()
        target = target.contiguous()

        # max_values: exactly torch.max(input, dim) semantics (shape, dtype).
        max_values, _ = torch.max(input, self.dim)

        # KLDivLoss elementwise term computed in Triton, then reduced in torch
        # to a 0-dim scalar tensor matching nn.KLDivLoss(reduction=...).
        M, K = input.shape
        BLOCK_K = triton.next_power_of_2(K)

        elem = torch.empty((M, K), device=input.device, dtype=input.dtype)
        _kl_div_loss_kernel[(M,)](
            input, target, max_values, elem,
            M, K,
            DIM=self.dim,
            BLOCK_K=BLOCK_K,
        )

        if self.reduction == "mean":
            loss = elem.mean()
        elif self.reduction == "batchmean":
            loss = elem.sum() / M
        else:  # "sum"
            loss = elem.sum()

        return max_values, loss
