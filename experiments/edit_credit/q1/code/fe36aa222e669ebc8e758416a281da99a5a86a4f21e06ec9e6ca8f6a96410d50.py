import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    K: tl.constexpr,
    H: tl.constexpr,
    O: tl.constexpr,
):
    # out[m] = prod_o sigmoid( h2[m,o] ),
    #   h2 = sigmoid( h1 ) @ W2^T + b2 , h1 = x @ W1^T + b1
    # One program per row; explicit reductions (no tl.dot, no cross-row mask).
    m = tl.program_id(0)

    offs_k = tl.arange(0, K)
    x = tl.load(x_ptr + m * K + offs_k).to(tl.float32)  # (K,)

    offs_h = tl.arange(0, H)
    w1 = tl.load(w1_ptr + offs_h[:, None] * K + offs_k[None, :]).to(
        tl.float32
    )  # (H, K)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float32)  # (H,)
    h1 = tl.sum(w1 * x[None, :], axis=1) + b1  # (H,)
    s1 = 1.0 / (1.0 + tl.exp(-h1))  # (H,)

    offs_o = tl.arange(0, O)
    w2 = tl.load(w2_ptr + offs_o[:, None] * H + offs_h[None, :]).to(
        tl.float32
    )  # (O, H)
    b2 = tl.load(b2_ptr + offs_o).to(tl.float32)  # (O,)
    h2 = tl.sum(w2 * s1[None, :], axis=1) + b2  # (O,)
    s2 = 1.0 / (1.0 + tl.exp(-h2))  # (O,)

    # prod over O (O == 1 here); use log-sum for a general, stable product
    res = tl.exp(tl.sum(tl.log(s2)))
    tl.store(out_ptr + m, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self._init_linear("fc1", input_size, hidden_size)
        self._init_linear("fc2", hidden_size, output_size)

    def _init_linear(self, name, in_f, out_f):
        k = 1.0 / (in_f ** 0.5)
        w = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.float32))
        b = nn.Parameter(torch.empty(out_f, dtype=torch.float32))
        torch.nn.init.uniform_(w, -k, k)
        torch.nn.init.uniform_(b, -k, k)
        self.register_parameter(name + "_weight", w)
        self.register_parameter(name + "_bias", b)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        O = self.output_size
        dev = x.device
        dt = x.dtype
        out = torch.empty((M,), dtype=dt, device=dev)
        if M == 0:
            return out
        grid = (M,)
        _fused_kernel[grid](
            x,
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
            self.fc2_bias,
            out,
            K=K,
            H=H,
            O=O,
        )
        return out
