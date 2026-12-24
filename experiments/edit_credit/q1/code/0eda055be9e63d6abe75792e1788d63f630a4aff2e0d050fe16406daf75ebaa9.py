import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_linear_kernel(
    x_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    in_size,
    inter_size,
    BLOCK_IN: tl.constexpr,
    BLOCK_INTER: tl.constexpr,
):
    # Single fused pass: out = fc2(tanh(fc1(x)))  then  (out > 0) & (out < 1)
    # x: [in_size], w1: [inter, in], b1: [inter]
    # w2: [in, inter], b2: [in]
    # intermediate vector h lives in registers; one program computes everything.
    i_offs = tl.arange(0, BLOCK_INTER)
    i_mask = i_offs < inter_size
    h = tl.zeros((BLOCK_INTER,), dtype=tl.float32)

    # fc1: h[i] = sum_k w1[i, k] * x[k]
    for k0 in range(0, in_size, BLOCK_IN):
        k_offs = k0 + tl.arange(0, BLOCK_IN)
        k_mask = k_offs < in_size
        x = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0)
        w1 = tl.load(w1_ptr + i_offs[:, None] * in_size + k_offs[None, :],
                     mask=i_mask[:, None] & k_mask[None, :], other=0.0)
        h += tl.sum(w1 * x[None, :], axis=1)
    b1 = tl.load(b1_ptr + i_offs, mask=i_mask, other=0.0)
    h = h + b1
    t = tl.math.tanh(h)

    # fc2: out[o] = sum_i t[i] * w2[o, i]  then bias + threshold mask
    for o0 in range(0, in_size, BLOCK_IN):
        o_offs = o0 + tl.arange(0, BLOCK_IN)
        o_mask = o_offs < in_size
        w2 = tl.load(w2_ptr + o_offs[:, None] * inter_size + i_offs[None, :],
                     mask=o_mask[:, None] & i_mask[None, :], other=0.0)
        acc = tl.sum(w2 * t[None, :], axis=1)
        b2 = tl.load(b2_ptr + o_offs, mask=o_mask, other=0.0)
        res = acc + b2
        out_val = (res > 0.0) & (res < 1.0)
        tl.store(out_ptr + o_offs, out_val, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = x.reshape(-1)
        out = torch.empty((self.input_size,), dtype=torch.bool, device=x.device)
        _fused_linear_tanh_linear_kernel[(1,)](
            x,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            out,
            self.input_size,
            self.intermediate_size,
            BLOCK_IN=128,
            BLOCK_INTER=64,
        )
        return out
