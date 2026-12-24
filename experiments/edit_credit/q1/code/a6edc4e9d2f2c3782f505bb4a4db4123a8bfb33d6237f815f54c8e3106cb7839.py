import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, MIN_VAL, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    u = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # acos(u) via identity atan2(sqrt(1-u^2), u) == 2*atan(sqrt((1-u)/(1+u)))
    # Exact on fp32, symmetric, valid for all u in [-1,1] including negatives.
    # No magic-number division (tl.fdiv is an op); 1-u/1+u stay >=0 since |u|<=1.
    one_m = 1.0 - u
    one_p = 1.0 + u
    r = tl.sqrt(tl.fdiv(one_m, one_p))
    ac = 2.0 * tl.atan(r)

    # torch.clamp_min(x, min_value): max(x, min_value); scalar broadcast.
    y = tl.maximum(ac, MIN_VAL)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        min_value = float(self.min_value)
        orig_shape = x.shape
        x2 = x.reshape(-1)
        n_elements = x2.numel()
        out = torch.empty_like(x2)
        if n_elements == 0:
            return out.reshape(orig_shape)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x2, out, min_value, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
