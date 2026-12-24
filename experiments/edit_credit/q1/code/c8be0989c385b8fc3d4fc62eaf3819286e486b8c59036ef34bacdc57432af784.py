import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_linear_kernel(
    x_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    in_size,
    inter_size,
    BLOCK_IN: tl.constexpr,
    BLOCK_INTER: tl.constexpr,
):
    # out = (fc2(tanh(fc1(x))) > 0) & (fc2(tanh(fc1(x))) < 1)
    # x: [in_size], w1: [inter, in], b1: [inter]
    # w2: [in, inter], b2: [in], out: [in_size] bool
    # The whole forward is a single program; the fixed grid of 256 programs
    # is tiled with tl.num_programs(0) so only program 0 does the work.
    if tl.program_id(0) != 0:
        return

    # h = x @ w1^T : [inter]
    h = tl.zeros((BLOCK_INTER,), dtype=tl.float32)
    for k0 in range(0, in_size, BLOCK_IN):
        k_offs = k0 + tl.arange(0, BLOCK_IN)
        k_mask = k_offs < in_size
        x = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0)
        for i0 in range(0, inter_size, BLOCK_INTER):
            i_offs = i0 + tl.arange(0, BLOCK_INTER)
            i_mask = i_offs < inter_size
            w = tl.load(w1_ptr + i_offs[:, None] * in_size + k_offs[None, :],
                        mask=i_mask[:, None] & k_mask[None, :], other=0.0)
            h += tl.sum(w * x[None, :], axis=1)
    i_offs = tl.arange(0, BLOCK_INTER)
    h_mask = i_offs < inter_size
    b1 = tl.load(b1_ptr + i_offs, mask=h_mask, other=0.0)
    h = h + b1
    t = tl.math.tanh(h)
    # out[o] = sum_i t[i] * w2[o, i] + b2[o]
    for o0 in range(0, in_size, BLOCK_IN):
        o_offs = o0 + tl.arange(0, BLOCK_IN)
        o_mask = o_offs < in_size
        w2 = tl.load(w2_ptr + o_offs[None, :] * inter_size + i_offs[:, None],
                     mask=o_mask[None, :] & h_mask[:, None], other=0.0)
        acc = tl.sum(w2 * t[:, None], axis=0)
        b2 = tl.load(b2_ptr + o_offs, mask=o_mask, other=0.0)
        res = acc + b2
        out_val = (res > 0) & (res < 1)
        tl.store(out_ptr + o_offs, out_val.to(out_ptr.dtype.element_ty), mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = x.reshape(-1)
        out = torch.empty((self.input_size,), dtype=torch.bool, device=x.device)
        BLOCK_IN = 128
        BLOCK_INTER = 64
        _linear_tanh_linear_kernel[(256,)](
            x,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            out,
            self.input_size,
            self.intermediate_size,
            BLOCK_IN=BLOCK_IN,
            BLOCK_INTER=BLOCK_INTER,
            num_warps=4,
        )
        return out
