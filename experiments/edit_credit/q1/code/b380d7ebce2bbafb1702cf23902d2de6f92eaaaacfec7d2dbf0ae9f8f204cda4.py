import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_selu_kernel(
    x_ptr, W_ptr, W1_ptr, W2_ptr, B_ptr, out_ptr,
    N, in_f, out_f,
    SCALE: tl.constexpr, ALPHA: tl.constexpr,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    o_offs = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    in_offs = tl.arange(0, BLOCK_IN)

    # load x[n, :] shape (BLOCK_IN,)
    x_row = tl.load(x_ptr + pid_n * in_f + in_offs)

    # compute bilinear: sum_{i,j} x[n,i] * W[o,i,j] * x[n,j]
    # W shape (out_f, in_f, in_f), W[o, i, j]
    # We accumulate over o in BLOCK_OUT, i and j in BLOCK_IN
    # For each o: dot over i,j of x[i] * W[o,i,j] * x[j]
    # = (x_vec @ W[o,:,:].T) @ x_vec  ... but W[o] is (in_f, in_f)
    # Actually: sum_i sum_j x[i]*W[o,i,j]*x[j]
    # Let's do: for each o, compute tmp[i] = sum_j W[o,i,j]*x[j], then result = sum_i x[i]*tmp[i]

    # Load W block: (BLOCK_OUT, BLOCK_IN, BLOCK_IN) -> too big for 3D in triton easily
    # Instead loop over i
    acc = tl.zeros((BLOCK_OUT,), dtype=x_ptr.dtype.element_ty)

    for i in tl.range(0, BLOCK_IN):
        # x_i = x[n, i]
        x_i_val = tl.sum(tl.where(in_offs == i, x_row, 0.0))
        # For each o, compute sum_j W[o, i, j] * x[j]
        # W[o, i, j] is at W_ptr + (pid_o*BLOCK_OUT + o_local)*in_f*in_f + i*in_f + j
        # Load W slice: for all o in block, all j in block_in
        # W[o_global, i, j] where o_global = pid_o*BLOCK_OUT + tl.arange(BLOCK_OUT)
        o_global = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
        # W index: o_global * in_f * in_f + i * in_f + j
        w_slice = tl.load(W_ptr + o_global[:, None] * (in_f * in_f) + i * in_f + in_offs[None, :])
        # w_slice shape (BLOCK_OUT, BLOCK_IN)
        # dot with x_row: sum_j w_slice[o, j] * x_row[j]
        tmp_o = tl.sum(w_slice * x_row[None, :], axis=1)  # (BLOCK_OUT,)
        acc += x_i_val * tmp_o

    # linear terms: sum_i x[n,i] * W1[i, o]
    # W1 shape (in_f, out_f), W1[i, o]
    w1_row = tl.load(W1_ptr + in_offs[:, None] * out_f + o_global[None, :])  # (BLOCK_IN, BLOCK_OUT)
    lin1 = tl.sum(w1_row * x_row[:, None], axis=0)  # (BLOCK_OUT,)

    # sum_j x[n,j] * W2[j, o]
    w2_row = tl.load(W2_ptr + in_offs[:, None] * out_f + o_global[None, :])  # (BLOCK_IN, BLOCK_OUT)
    lin2 = tl.sum(w2_row * x_row[:, None], axis=0)  # (BLOCK_OUT,)

    # bias
    b_val = tl.load(B_ptr + o_global)  # (BLOCK_OUT,)

    result = acc + lin1 + lin2 + b_val

    # SELU: scale * x if x > 0 else scale * alpha * (exp(x) - 1)
    selu = tl.where(result > 0,
                    SCALE * result,
                    SCALE * ALPHA * (tl.exp(result) - 1.0))

    tl.store(out_ptr + pid_n * out_f + o_global, selu)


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
        W1 = self.bmm.weight1    # (in_f, out_f)
        W2 = self.bmm.weight2    # (in_f, out_f)
        B = self.bmm.bias        # (out_f,)

        out = torch.empty((N, out_f), device=x.device, dtype=x.dtype)

        BLOCK_IN = triton.next_power_of_2(in_f)
        BLOCK_OUT = min(triton.next_power_of_2(out_f), 64)

        SELU_SCALE = 1.0507009873554804934193349852946
        SELU_ALPHA = 1.67326324235437728431

        grid = (N, triton.cdiv(out_f, BLOCK_OUT))
        _bilinear_selu_kernel[grid](
            x, W, W1, W2, B, out,
            N, in_f, out_f,
            SCALE=SELU_SCALE, ALPHA=SELU_ALPHA,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
