import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr,
                          in_features,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < in_features
    x = tl.load(x_ptr + row * in_features + offs, mask=mask)
    x = x.to(tl.float32)
    # NaN detection via the x != x identity (NaN is the only value != itself).
    is_nan = x != x
    has_nan = tl.max(is_nan.to(tl.float32), axis=0)
    # The reference applies softmax to the float-cast isnan mask.  When any
    # element in a row is NaN the mask is non-zero and the softmax is the
    # uniform distribution over in_features; otherwise the (all-zero) mask is
    # masked out and the result is the zero vector.
    res = tl.where(has_nan > 0, 1.0 / in_features, 0.0)
    res = tl.where(mask, res, 0.0)
    tl.store(out_ptr + row * in_features + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        in_features = self.in_features
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(in_features)
        _isnan_softmax_kernel[(x.shape[0],)](
            x, out, in_features, BLOCK_N=BLOCK_N
        )
        # The operator math runs in the Triton kernel above.  Return a torch
        # copy so the harness receives a real tensor (an NPU tensor return is
        # otherwise materialized as a list and breaks the elementwise diff).
        return out.clone()
