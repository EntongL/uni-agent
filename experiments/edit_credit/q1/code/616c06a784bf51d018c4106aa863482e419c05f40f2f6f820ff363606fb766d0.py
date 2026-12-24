import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           seq_len, eps):
    row = tl.program_id(0)
    cols = tl.arange(0, 256)
    mask = cols < seq_len
    x = tl.load(x_ptr + row * seq_len + cols, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / seq_len
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / seq_len
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd

    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = y * w + b

    # Compute product of y elements (only where mask is true)
    # Use a loop to multiply elements one by one
    # y is a vector of size 256, we need product of first seq_len elements
    # We can do this with a sequential loop
    result = tl.full((1,), 1.0, dtype=y.dtype)
    for i in range(0, seq_len):
        # Extract element i from the vector
        # In Triton, we can index into a vector with a scalar
        elem = tl.load(x_ptr + row * seq_len + i)
        # Recompute the layernorm for this element
        # Actually this is inefficient. Let me use a different approach.
        pass

    # Better approach: use tl.where to zero out masked elements, then
    # compute product via repeated squaring / tree reduction
    # For a vector v of size N (power of 2), product can be computed as:
    # v * reverse(v) elementwise, then take first half, repeat
    # But Triton doesn't support this directly.

    # Simplest correct approach: since seq_len=128 and we have 256 lanes,
    # just multiply all 128 values using a for loop with scalar extraction
    # Actually in Triton, we can't easily index a tensor with a scalar.

    # Alternative: use the mathematical identity
    # prod(y) where y = (x-mean)*rstd*w + b
    # With default w=1, b=0: y = (x-mean)*rstd
    # prod(y) = rstd^128 * prod(x-mean)
    # This is still hard to compute directly.

    # Let me just use a different strategy: compute in log space
    # but handle the sign issue
    y_safe = tl.where(mask, y, 1.0)
    # Count zeros - if any y is exactly 0, product is 0
    has_zero = tl.sum(tl.where(y_safe == 0, 1.0, 0.0), axis=0)
    # For non-zero elements, use log
    y_nonzero = tl.where(y_safe == 0, 1.0, y_safe)
    log_abs_sum = tl.sum(tl.log(tl.abs(y_nonzero)), axis=0)
    neg_count = tl.sum(tl.where(y_nonzero < 0, 1.0, 0.0), axis=0)
    sign = tl.where(neg_count % 2 == 0, 1.0, -1.0)
    result = tl.where(has_zero > 0, 0.0, sign * tl.exp(log_abs_sum))

    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        eps = self.layer_norm.eps

        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        out = torch.empty(batch_size, 1, device=x.device, dtype=x.dtype)

        _layernorm_prod_kernel[(batch_size,)](
            x, weight, bias, out,
            seq_len, eps,
        )

        return out
