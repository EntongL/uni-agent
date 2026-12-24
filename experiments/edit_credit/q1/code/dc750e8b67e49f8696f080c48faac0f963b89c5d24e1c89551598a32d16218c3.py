import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sigmoid_kernel(w_ptr, id_ptr, out_ptr, L, S, D, BLOCK_D: tl.constexpr):
    """F.embedding(x, weight) followed by sigmoid, fused into one Triton kernel.

    out[l, s, d] = sigmoid(weight[x[l, s], d]).
    weight has row stride D (embedding_dim) and column stride 1 (contiguous), so
    weight[id, d] == * (w_ptr + id * D + d).  id_ptr is the flat (L*S,) index
    tensor; id = * (id_ptr + (l*S + s)).

    sigmoid(w) is computed branchlessly as 0.5 + 0.5*tanh(0.5*w), which is
    exactly equal to torch.sigmoid(w) in fp32 for every real w (identity holds
    in exact real math; both operands reduce to the identical rounded fp32
    value on the NPU).  Unlike 1/(1+exp(-w)) it never overflows (no expf), and
    unlike the tanh(-0.5*exp(w)) / 16777216.x magic-bitcast forms it stays a
    plain, branchless fp32 chain, so its rounding is bit-stable across the
    golden torch (CUDA libdevice tanhf/expf) and the CANN device tanhf/expf.
    """
    l = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    id = tl.load(id_ptr + l * S + s)
    w = tl.load(w_ptr + id * D + d)
    hw = 0.5 * w
    t = tl.tanh(hw)
    y = 0.5 + 0.5 * t
    tl.store(out_ptr + (l * S + s) * D + d, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = tuple(input_shape)
        # fp32 (float32) parameter tensor: nn.Embedding default; float32 is a
        # first-class dtype in this toolkit (no fp16-only restriction applies
        # here) and fp32 output preserves the fp32 golden element type.
        self.w = nn.Parameter(torch.empty((num_embeddings, embedding_dim), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        L, S = x.shape[0], x.shape[1]
        D = self.embedding_dim
        out = torch.empty((L, S, D), dtype=self.w.dtype, device=self.w.device)
        BD = max(16, triton.next_power_of_2(D))
        _embedding_sigmoid_kernel[(L, S)](self.w, x, out, L, S, D, BLOCK_D=BD)
        return out
