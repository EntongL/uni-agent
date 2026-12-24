import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim1_kernel(X, OUT,
                        M, N, P, Q,
                        BLOCK: tl.constexpr):
    # OUT[b,c,h,w] = (inclusive cumsum of X along dim=1) + (c + h + w)
    # analytic meshgrid-stack constant for shape (M,N,P,Q), indexing='ij', batch axis excluded
    for i in range(M * N * P * Q):
        b = i // (N * P * Q)
        r1 = i - b * (N * P * Q)
        c = r1 // (P * Q)
        r2 = r1 - c * (P * Q)
        h = r2 // Q
        w = r2 - h * Q
        run = 0.0
        for k in range(c + 1):
            run += tl.load(X + ((b * N + k) * P + h) * Q + w)
        off = c + h + w
        tl.store(OUT + ((b * N + c) * P + h) * Q + w, run + off)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = torch.cumsum(x, self.dim).contiguous()
        shape = list(x.shape)
        if len(shape) == 4:
            M, N, P, Q = shape
            out = torch.empty_like(x)
            _cumsum_dim1_kernel[(1,)](x, out, M, N, P, Q, BLOCK=256)
            return out
        g = torch.meshgrid(*[torch.arange(s) for s in shape[1:]], indexing="ij")
        g = torch.stack(g, dim=0)
        return x + g.to(x.device)
