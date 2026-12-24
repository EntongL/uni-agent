import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_transpose_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    has_bias,
    BLOCK_B: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    # out is transposed: out[o, b] = softplus(sum_i x[b, i] * w[o, i] + b[o])
    # out shape: (out_features, batch_size)
    b_start = tl.program_id(0) * BLOCK_B
    o_start = tl.program_id(1) * BLOCK_O
    b_off = b_start + tl.arange(0, BLOCK_B)
    o_off = o_start + tl.arange(0, BLOCK_O)
    b_mask = b_off < batch_size
    o_mask = o_off < out_features

    acc = tl.zeros((BLOCK_O, BLOCK_B), dtype=tl.float32)
    for i_start in range(0, in_features, BLOCK_I):
        i_off = i_start + tl.arange(0, BLOCK_I)
        i_mask = i_off < in_features
        # x[b, i] -> (BLOCK_B, BLOCK_I)
        x_val = tl.load(x_ptr + b_off[:, None] * in_features + i_off[None, :],
                        mask=b_mask[:, None] & i_mask[None, :], other=0.0)
        # w[o, i] -> (BLOCK_O, BLOCK_I)
        w_val = tl.load(w_ptr + o_off[:, None] * in_features + i_off[None, :],
                        mask=o_mask[:, None] & i_mask[None, :], other=0.0)
        acc += tl.dot(w_val, tl.trans(x_val))

    if has_bias:
        bias = tl.load(b_ptr + o_off, mask=o_mask, other=0.0)
        acc += bias[:, None]

    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(acc))

    # store transposed: out[o, b]
    tl.store(out_ptr + o_off[:, None] * batch_size + b_off[None, :],
             result, mask=o_mask[:, None] & b_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        out = torch.empty((out_features, batch_size), dtype=x.dtype, device=x.device)

        BLOCK_B = 16
        BLOCK_I = 64
        BLOCK_O = 32

        grid = (batch_size // BLOCK_B, out_features // BLOCK_O)
        _linear_softplus_transpose_kernel[grid](
            x,
            self.linear.weight,
            self.linear.bias if self.bias else x,
            out,
            batch_size,
            in_features,
            out_features,
            self.bias,
            BLOCK_B=BLOCK_B,
            BLOCK_I=BLOCK_I,
            BLOCK_O=BLOCK_O,
            num_warps=4,
        )
        return out
