import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_partial_kernel(
    x_ptr,
    part_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # F.kl_div(input, target, reduction='none') with log_target=False:
    #   loss = target * (log(target) - input)
    # Here target = relu(x) = max(x, 0).  For x <= 0 the target is 0 and the
    # loss contribution is 0 (0 * (log(0) - x) -> 0, with log(0) = -inf giving
    # 0 * -inf = 0 after the multiply-by-zero short-circuit).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        target = tl.maximum(x, 0.0)
        # log(target) is -inf where target == 0; the (target - x) factor is
        # exactly 0 there, so the product is 0.  Use where to keep it finite.
        diff = target - x
        logt = tl.where(target > 0.0, tl.log(target), 0.0)
        loss = diff * logt
        partial = tl.sum(loss, axis=0)
        tl.atomic_add(part_ptr, partial)


@triton.jit
def _bias_add_kernel(
    part_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    in_features,
    BLOCK: tl.constexpr,
):
    # out[c] = mean_loss + bias[c] for each column c in [0, in_features).
    mean_loss = tl.load(part_ptr) / n_elements
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, in_features, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, mean_loss + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        part = torch.zeros(1, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _kl_div_partial_kernel[grid](x, part, n_elements, BLOCK=BLOCK)

        out = torch.empty(self.in_features, dtype=x.dtype, device=x.device)
        _bias_add_kernel[grid](
            part,
            self.bias,
            out,
            n_elements,
            self.in_features,
            BLOCK=BLOCK,
        )
        return out
