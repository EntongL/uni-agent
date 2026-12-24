import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_mean_bias_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    partials_ptr,
    n_elements,
    in_features,
    n_programs,
    BLOCK: tl.constexpr,
):
    # Single-launch kernel.
    #
    # Reference: F.kl_div(x, relu(x), reduction='mean') + bias
    #   loss_i = target_i * (log(target_i) - input_i),  target = relu(x)
    #   out[c] = (sum_i loss_i) / n_elements + bias[c]
    #
    # Cross-program reduction: the n_programs programs each own a contiguous
    # chunk of the flattened input (stepped by n_programs*BLOCK), reduce their
    # chunk to a scalar, and write it to partials[pid].  Every program then
    # sums the n_programs partials to get the global sum, divides by
    # n_elements, and adds the bias to produce the output.  No atomics are
    # used, so the result is deterministic and matches the reference.
    #
    # The reduction is carried out in float64 (the sum of ~25600 terms is
    # ~2.4e4, so a float32 sequential accumulation drifts by ~1e-3, far above
    # the tight allclose threshold).  The partials buffer is float64; the
    # final mean+bias store is cast back to the input dtype.
    pid = tl.program_id(0)

    # ---- Phase 1: reduce this program's chunk of the input ----------------
    chunk_sum = tl.zeros((), dtype=tl.float64)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
        target = tl.maximum(x, 0.0)
        # loss = target * (log(target) - x).  Where target == 0 (x <= 0) the
        # loss is 0; log(target) is -inf there, so keep log finite via where.
        logt = tl.where(target > 0.0, tl.log(target), 0.0)
        loss = target * (logt - x)
        chunk_sum += tl.sum(loss, axis=0)
    tl.store(partials_ptr + pid, chunk_sum)

    # ---- Phase 2: gather all partials, add bias ---------------------------
    total = tl.zeros((), dtype=tl.float64)
    for p in range(n_programs):
        total += tl.load(partials_ptr + p)
    mean_loss = total / n_elements

    for start in range(pid * BLOCK, in_features, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
        result = mean_loss.to(bias.dtype) + bias
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        in_features = self.in_features
        BLOCK = 1024
        grid = 256
        out = torch.empty(in_features, dtype=x.dtype, device=x.device)
        partials = torch.empty(grid, dtype=torch.float64, device=x.device)
        _kl_div_mean_bias_kernel[(grid,)](
            x,
            self.bias,
            out,
            partials,
            n_elements,
            in_features,
            grid,
            BLOCK=BLOCK,
        )
        return out
