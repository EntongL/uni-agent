import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M,
                  K1: tl.constexpr, N1: tl.constexpr, K2: tl.constexpr, N2: tl.constexpr,
                  BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # ---- Stage 1: h[m, n1] = sum_k1 x[m, k1] * w1[n1, k1] + b1[n1] ----
    offs_n1 = tl.arange(0, N1)
    offs_k1 = tl.arange(0, K1)
    x = tl.load(x_ptr + offs_m[:, None] * K1 + offs_k1[None, :],
                mask=m_mask[:, None], other=0.0).to(tl.float32)
    w1 = tl.load(w1_ptr + offs_n1[None, :] * K1 + offs_k1[:, None]).to(tl.float32)
    h = tl.sum(x[:, :, None] * w1[None, :, :], axis=1)
    b1 = tl.load(b1_ptr + offs_n1).to(tl.float32)
    h += b1[None, :]

    # ---- Stage 2: SELU + Threshold(0, 0) in-place ----
    alpha: tl.constexpr = 1.6732632423543772
    scale: tl.constexpr = 1.0507009873554805
    h = tl.where(h > 0, scale * h, alpha * scale * (tl.exp(h) - 1))
    h = tl.where(h > 0, h, 0.0)

    # ---- Stage 3: out[m, n2] = sum_k2 h[m, k2] * w2[n2, k2] + b2[n2] ----
    offs_n2 = tl.arange(0, N2)
    offs_k2 = tl.arange(0, K2)
    w2 = tl.load(w2_ptr + offs_n2[None, :] * K2 + offs_k2[:, None]).to(tl.float32)
    out = tl.sum(h[:, :, None] * w2[None, :, :], axis=1)
    b2 = tl.load(b2_ptr + offs_n2).to(tl.float32)
    out += b2[None, :]

    tl.store(out_ptr + offs_m[:, None] * N2 + offs_n2[None, :], out,
             mask=m_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.w1 = torch.nn.Parameter(torch.empty(hidden_size, input_size))
        self.b1 = torch.nn.Parameter(torch.empty(hidden_size))
        self.w2 = torch.nn.Parameter(torch.empty(output_size, hidden_size))
        self.b2 = torch.nn.Parameter(torch.empty(output_size))
        self.reset_parameters()

    def reset_parameters(self):
        nn_fan = torch.nn.init
        nn_fan.kaiming_uniform_(self.w1, a=5 ** 0.5)
        bound1 = (1.0 / self.w1.shape[1]) ** 0.5
        nn_fan.uniform_(self.b1, -bound1, bound1)
        nn_fan.kaiming_uniform_(self.w2, a=5 ** 0.5)
        bound2 = (1.0 / self.w2.shape[1]) ** 0.5
        nn_fan.uniform_(self.b2, -bound2, bound2)

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size

        out = torch.empty((M, N2), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(M, 32),)
        _fused_kernel[grid](
            x, self.w1, self.b1, self.w2, self.b2, out,
            M,
            K1=K1, N1=N1, K2=K2, N2=N2,
            BLOCK_M=32,
        )
        return out
