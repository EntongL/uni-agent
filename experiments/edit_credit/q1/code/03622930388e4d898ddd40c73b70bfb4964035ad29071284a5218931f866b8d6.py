import torch
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(
    XPtr, OutPtr, HALF_LAST, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < HALF_LAST
    half_ptr = row * HALF_LAST * 2
    x = tl.load(XPtr + half_ptr + cols, mask=mask, other=0.)
    x_gate = tl.load(XPtr + half_ptr + HALF_LAST + cols, mask=mask, other=0.)
    x = tl.maximum(x, 0.)
    x_gate = tl.maximum(x_gate, 0.)
    out = x * tl.sigmoid(x_gate)
    tl.store(OutPtr + row * HALF_LAST + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        last = shape[-1]
        half_last = last // 2
        rows = torch.prod(torch.tensor(shape[:-1], dtype=torch.int64)).item()
        flat_in = x.reshape(rows, last)
        out = torch.empty((rows, half_last), dtype=x.dtype, device=x.device)
        blk = max(16, half_last)
        _relu6_glu_kernel[(rows,)](flat_in, out, half_last, BLOCK=blk)
        return out.reshape(*shape[:-1], half_last)
