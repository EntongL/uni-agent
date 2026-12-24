import torch
import triton
import triton.language as tl


@triton.jit
def _isin_exp_kernel(x_ptr, values_ptr, out_ptr, x_len, values_len,
                      BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    x_off = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_len
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0)

    # For each x element, check if it is in values.
    # values is small; loop over it in tiles.
    found = tl.zeros([BLOCK_X], dtype=tl.int1)
    v_start = 0
    while v_start < values_len:
        v_off = v_start + tl.arange(0, BLOCK_V)
        v_mask = v_off < values_len
        v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)
        # compare each x against each value
        match = (x_vals[:, None] == v_vals[None, :])
        found = found | tl.max(match.to(tl.int1), axis=1)
        v_start += BLOCK_V

    result = tl.exp(found.to(tl.float32))
    tl.store(out_ptr + x_off, result, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, values):
        x = x.contiguous()
        values = values.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        x_len = x.numel()
        values_len = values.numel()
        BLOCK_X = 128
        BLOCK_V = 128
        grid = (triton.cdiv(x_len, BLOCK_X),)
        _isin_exp_kernel[grid](
            x, values, out, x_len, values_len,
            BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V,
        )
        return out
