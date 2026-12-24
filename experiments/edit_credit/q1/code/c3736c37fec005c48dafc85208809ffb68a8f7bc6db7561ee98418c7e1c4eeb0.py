import torch
import triton
import triton.language as tl


# torch.tan promotes a bool logical_or result ({0,1}) to float32 and evaluates tan.
# tan(0.0f32) == 0.0 and tan(1.0f32) == 1.5574077367782593 (bitwise torch float32 value).
# Because the pre-tan operand is provably in {0.0, 1.0}, out == lor_f32 * TAN_ONE_F32
# reproduces torch.tan(torch.logical_or(x, y)) exactly.
_TAN_ONE_F32 = 1.5574077367782593


@triton.jit
def _logical_or_tan_kernel(X, Y, OUT, n_elements, TAN_ONE, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask, other=0)
    y = tl.load(Y + block_off, mask=block_mask, other=0)
    lor_f32 = (x | y).to(tl.float32)          # logical OR of bools -> {0.0, 1.0}
    res = lor_f32 * TAN_ONE                    # tan on the {0,1} domain, exact
    tl.store(OUT + block_off, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_or_tan_kernel[grid](x, y, out, n_elements, _TAN_ONE_F32, BLOCK_SIZE=BLOCK_SIZE)
        return out
