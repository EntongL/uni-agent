import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, batch, seq_len, BLOCK: tl.constexpr):
    # each program handles one batch row
    row = tl.program_id(0)
    # output length is seq_len // 2
    out_len = seq_len // 2
    for o_start in range(0, out_len, BLOCK):
        o_idx = o_start + tl.arange(0, BLOCK)
        o_mask = o_idx < out_len
        # load two elements for each output
        in_idx0 = 2 * o_idx
        in_idx1 = 2 * o_idx + 1
        x0 = tl.load(x_ptr + row * seq_len + in_idx0, mask=o_mask, other=0.0)
        x1 = tl.load(x_ptr + row * seq_len + in_idx1, mask=o_mask, other=0.0)
        # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
        # softplus(x) = ln(1 + exp(x))
        # use stable softplus: max(x,0) + ln(1 + exp(-|x|))
        sp0 = tl.maximum(x0, 0) + tl.log(1 + tl.exp(-tl.abs(x0)))
        sp1 = tl.maximum(x1, 0) + tl.log(1 + tl.exp(-tl.abs(x1)))
        mish0 = x0 * tl.tanh(sp0)
        mish1 = x1 * tl.tanh(sp1)
        result = (mish0 + mish1) / 2
        tl.store(out_ptr + row * out_len + o_idx, result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        seq_len = x.shape[1]
        out = torch.empty((batch, seq_len // 2), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (batch,)
        _mish_avgpool1d_kernel[grid](x, out, batch, seq_len, BLOCK=BLOCK)
        return out
