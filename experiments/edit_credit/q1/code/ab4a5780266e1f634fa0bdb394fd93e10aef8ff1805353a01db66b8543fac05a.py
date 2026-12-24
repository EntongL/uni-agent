import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_selu_kernel(
    x_ptr, W_ptr, B_ptr, out_ptr,
    N, in_f, out_f,
    SCALE: tl.constexpr, ALPHA: tl.constexpr,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    o_global = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    in_offs = tl.arange(0, BLOCK_IN)

    # mask for in_f (in case BLOCK_IN > in_f)
    in_mask = in_offs < in_f

    # load x[n, :] shape (BLOCK_IN,)
    x_row = tl.load(x_ptr + pid_n * in_f + in_offs, mask=in_mask, other=0.0)

    # Bilinear: sum_{i,j} x[n,i] * W[o,i,j] * x[n,j]
    # W shape (out_f, in_f, in_f), W[o, i, j] at W_ptr + o*in_f*in_f + i*in_f + j
    # Loop over i, for each i: tmp[o] = sum_j W[o,i,j]*x[j], then acc[o] += x[i]*tmp[o]
    acc = tl.zeros((BLOCK_OUT,), dtype=x_ptr.dtype.element_ty)

    for i in tl.range(0, BLOCK_IN):
        i_mask = i < in_f
        x_i_val = tl.load(x_ptr + pid_n * in_f + i)
        # Load W[o_global, i, j] for all j: shape (BLOCK_OUT, BLOCK_IN)
        # W index: o_global * (in_f*in_f) + i * in_f + in_offs
        w_slice = tl.load(
            W_ptr + o_global[:, None] * (in_f * in_f) + i * in_f + in_offs[None, :],
            mask=(in_offs < in_f)[None, :],
            other=0.0,
        )
        # tmp[o] = sum_j w_slice[o, j] * x_row[j]
        tmp_o = tl.sum(w_slice * x_row[None, :], axis=1)
        acc += x_i_val * tmp_o

    # bias
    b_val = tl.load(B_ptr + o_global)

    result = acc + b_val

    # SELU: scale * x if x > 0 else scale * alpha * (exp(x) - 1)
    selu = tl.where(result > 0,
                    SCALE * result,
                    SCALE * ALPHA * (tl.exp(result) - 1.0))

    out_mask = o_global < out_f
    tl.store(out_ptr + pid_n * out_f + o_global, selu, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        N, in_f = x.shape
        out_f = self.out_features
        W = self.bmm.weight      # (out_f, in_f, in_f)
        B = self.bmm.bias        # (out_f,)

        out = torch.empty((N, out_f), device=x.device, dtype=x.dtype)

        BLOCK_IN = triton.next_power_of_2(in_f)
        BLOCK_OUT = min(triton.next_power_of_2(out_f), 64)

        SELU_SCALE = 1.0507009873554804934193349852946
        SELU_ALPHA = 1.67326324235437728431

        grid = (N, triton.cdiv(out_f, BLOCK_OUT))
        _bilinear_selu_kernel[grid](
            x, W, B, out,
            N, in_f, out_f,
            SCALE=SELU_SCALE, ALPHA=SELU_ALPHA,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
