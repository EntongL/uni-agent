import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_dot_bias_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # x: (N,), w: (N,), b: (N,)
    # out[i] = dot(x, sign(w)) + sign(b[i])
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Compute scalar dot = sum(x[j] * sign(w[j]))
    # Each program computes the full dot via a loop over tiles, then handles its bias block.
    # Simpler: single program computes dot once. But we launch one program for simplicity.
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    # loop over full N in BLOCK tiles
    for start in tl.range(0, N, BLOCK_SIZE):
        j = start + tl.arange(0, BLOCK_SIZE)
        m2 = j < N
        xv = tl.load(x_ptr + j, mask=m2)
        wv = tl.load(w_ptr + j, mask=m2)
        sw = tl.where(wv > 0, 1.0, tl.where(wv < 0, -1.0, 0.0)).to(x_ptr.dtype.element_ty)
        acc += tl.sum(xv * sw, 0)

    bv = tl.load(b_ptr + offs, mask=mask)
    sb = tl.where(bv > 0, 1.0, tl.where(bv < 0, -1.0, 0.0)).to(x_ptr.dtype.element_ty)
    res = acc + sb
    tl.store(out_ptr + offs, res, mask=mask)


def _sign_torch_like(t):
    # helper not used; kept minimal
    return t


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.input_size = input_size

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.numel()
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        out = torch.empty_like(bias)

        BLOCK_OUT = 128
        grid = (triton.cdiv(N, BLOCK_OUT),)
        # single program computes the dot; but we launch BLOCK_OUT grid programs.
        # To avoid redundant dot recomputation issues (still correct), use one program.
        # Use one program that loops over all N for both dot and bias.
        _sign_dot_bias_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_OUT)
        return out
