import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_mse_kernel(
    x_ptr, y_ptr, out_ptr,
    num_features, height, width,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) slice.
    # x layout: [batch, num_features, height, width]
    # For a given (b, c), the slice is contiguous of size height*width.
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * num_features + c) * height * width
    n = height * width

    # Compute mean and variance over the slice.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / n
    var = total_sq / n - mean * mean
    var = tl.maximum(var, 1e-5)
    rstd = 1.0 / tl.sqrt(var)

    # Normalize and compute MSE against y.
    loss_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        tl.store(out_ptr + base + idx, norm.to(out_ptr.dtype.element_ty), mask=mask)
        diff = norm - yv
        loss_sum += tl.sum(diff * diff)

    loss = loss_sum / n
    tl.store(out_ptr + (b * num_features + c) * height * width + n, loss)


class ModelNew(nn.Module):
    def __init__(self, num_features, batch_norm_momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.batch_norm_momentum = batch_norm_momentum

    def forward(self, x, y):
        batch, num_features, height, width = x.shape
        out = torch.empty_like(x)
        # loss stored in a separate buffer: [batch * num_features]
        loss_buf = torch.empty(batch * num_features, device=x.device, dtype=torch.float32)

        # We need out to hold both normalized values and per-slice losses.
        # Allocate a combined buffer: normalized [batch, C, H, W] + losses [batch*C]
        total_elems = batch * num_features * height * width
        combined = torch.empty(total_elems + batch * num_features, device=x.device, dtype=x.dtype)
        norm_out = combined[:total_elems].view(batch, num_features, height, width)
        loss_out = combined[total_elems:]

        BLOCK = 1024
        grid = (batch, num_features)
        _bn_mse_kernel[grid](
            x, y, combined,
            num_features, height, width,
            BLOCK=BLOCK,
        )
        loss = torch.mean(loss_out)
        return loss
