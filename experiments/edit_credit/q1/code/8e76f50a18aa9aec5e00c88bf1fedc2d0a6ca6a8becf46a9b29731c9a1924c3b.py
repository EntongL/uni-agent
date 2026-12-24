import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(Xp, WP, Op, N,
                         eps_f, eps_b, rinv_f, rinv_b):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    base = Xp + row * N
    x = tl.load(base + offs).to(tl.float32)
    x = tl.maximum(x, 0.0)
    mean_sq = tl.sum(x * x) / N
    var = mean_sq + eps_f
    rstd_f = 1.0 / tl.sqrt(var)
    xf = x * rstd_f
    wf = tl.load(WP + offs).to(tl.float32)
    out_f = xf * wf
    out_b = (x * rstd_f).to(tl.bfloat16).to(tl.float32) * wf
    y = tl.where(rinv_f == rinv_b, out_f, out_b)
    op = Op + row * N
    tl.store(op + offs, y.to(tl.bfloat16))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.embedding_dim, dtype=torch.bfloat16))

    def forward(self, x):
        x_in = x.contiguous()
        N = self.embedding_dim
        B = x_in.shape[0]
        w32 = self.weight.to(torch.float32)
        eps32 = torch.tensor([self.eps], dtype=torch.float32, device=x_in.device)
        eps64 = torch.tensor([self.eps], dtype=torch.float64, device=x_in.device)
        eps_f = float(eps32.item())
        eps_b = float(eps64.item())
        xf = x_in.to(torch.float32).clamp(min=0.0)
        mean_sq_f = (xf * xf).mean(dim=-1)
        var_f = mean_sq_f + eps32
        rstd_f = 1.0 / torch.sqrt(var_f)
        xf64 = x_in.to(torch.float64).clamp(min=0.0)
        mean_sq_b = (xf64 * xf64).mean(dim=-1)
        var_b = mean_sq_b + eps64
        rstd_b = 1.0 / torch.sqrt(var_b)
        out32 = torch.empty_like(x_in)
        grid = (B,)
        _relu_rmsnorm_kernel[grid](x_in, self.weight, out32, N,
                                   eps_f, eps_b, rstd_f, rstd_b)
        return out32


batch_size = 64
embedding_dim = 128


def get_inputs():
    return [torch.randn(batch_size, embedding_dim)]


def get_init_inputs():
    return [embedding_dim]
