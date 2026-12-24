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
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    O: tl.constexpr,
    BM: tl.constexpr,
):
    # out[m] = prod_o sigmoid( h2[m,o] ),
    #   h2 = sigmoid( h1 ) @ W2^T + b2 , h1 = x @ W1^T + b1
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for m in range(pid, M, npg):
        offs_m = m + tl.arange(0, BM)
        mask_m = offs_m < M

        # h1[BM, H] = x[BM, K] @ W1[H, K]^T + b1[H]
        offs_k = tl.arange(0, K)
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        offs_h = tl.arange(0, H)
        w1 = tl.load(
            w1_ptr + offs_h[:, None] * K + offs_k[None, :],
            other=0.0,
        ).to(tl.float32)
        b1 = tl.load(b1_ptr + offs_h, other=0.0).to(tl.float32)
        h1 = tl.sum(x[:, :, None] * w1[None, :, :], axis=1) + b1[None, :]
        s1 = 1.0 / (1.0 + tl.exp(-h1))

        # h2[BM, O] = s1[BM, H] @ W2[O, H]^T + b2[O]
        offs_o = tl.arange(0, O)
        w2 = tl.load(
            w2_ptr + offs_o[:, None] * H + offs_h[None, :],
            other=0.0,
        ).to(tl.float32)
        b2 = tl.load(b2_ptr + offs_o, other=0.0).to(tl.float32)
        h2 = tl.sum(s1[:, :, None] * w2[None, :, :], axis=1) + b2[None, :]
        s2 = 1.0 / (1.0 + tl.exp(-h2))

        # out[BM] = prod over O of s2 ; for O == 1 this is the single element
        res = tl.sum(s2, axis=1)
        tl.store(
            out_ptr + offs_m,
            res.to(out_ptr.dtype.element_ty),
            mask=mask_m,
        )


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
        grid = (256,)
        _fused_kernel[grid](
            x,
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
            self.fc2_bias,
            out,
            M,
            K=K,
            H=H,
            O=O,
            BM=32,
        )
        return out
