import torch
import triton
import triton.language as tl


# Reference operator:
#   x = torch.log(x)
#   x = torch.isnan(x)
# i.e. out[i] = isnan(log(x[i])).
#
# IEEE/elementwise identity for finite+infinite float32 inputs:
#   log(x) is NaN  <=>  x is NaN  OR  x < 0
#     x = NaN     -> log NaN      (True)
#     x < 0       -> log NaN      (True)   (covers x = -inf as well)
#     x == +0/-0  -> log -inf     (False)
#     x > 0 finite-> log finite   (False)
#     x == +inf   -> log +inf     (False)
# So out = isnan(x) | (x < 0), which is exact and avoids relying on the
# backend log-of-negative producing NaN.

@triton.jit
def _log_isnan_1d_kernel(XP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    # log then isnan, computed algebraically (exact for float32).
    nan_src = (x != x)          # source already NaN -> log NaN
    neg_finite = (x < 0)        # negative (incl. -inf) -> log NaN
    out = nan_src | neg_finite
    tl.store(OP + offs, out, mask=mask)


@triton.jit
def _log_isnan_loop_kernel(XP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed-grid looping variant: program p strides by num_programs.
    base = tl.program_id(0)
    step = tl.num_programs(0)
    for start in tl.range(base, n_elements, step):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(XP + offs, mask=mask)
        nan_src = (x != x)
        neg_finite = (x < 0)
        out = nan_src | neg_finite
        tl.store(OP + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)

        if n_elements == 0:
            return out.reshape(orig_shape)

        BLOCK_SIZE = 128
        # Number of 1D programs to cover n_elements exactly (ceil).
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        if nprog <= 65535:
            _log_isnan_1d_kernel[(nprog,)](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # Large tensor: fixed grid of 256 looping programs.
            LOOP_GRID = 256
            _log_isnan_loop_kernel[(LOOP_GRID,)](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(orig_shape)
