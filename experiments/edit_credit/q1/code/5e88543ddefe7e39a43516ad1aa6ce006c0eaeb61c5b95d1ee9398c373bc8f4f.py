import torch
import triton
import triton.language as tl


@triton.jit
def _polar_any_reduce1(X, OUT_R, OUT_I, M, N, BLOCK_IN: tl.constexpr):
    # x shape (M, N); any over dim 1 -> (M,); polar elementwise
    row = tl.program_id(0)
    x_base = X + row * N
    acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_IN):
        cols = start + tl.arange(0, BLOCK_IN)
        mask = cols < N
        vals = tl.load(x_base + cols, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.float32)
        acc = tl.maximum(acc, nz)
    anyval = tl.max(acc, 0)  # scalar 0.0 or 1.0
    rho = anyval
    theta = anyval
    r = rho * tl.cos(theta)
    im = rho * tl.sin(theta)
    tl.store(OUT_R + row, r)
    tl.store(OUT_I + row, im)


@triton.jit
def _polar_any_reduce0(X, OUT_R, OUT_I, M, N, BLOCK_IN: tl.constexpr):
    # x shape (M, N); any over dim 0 -> (N,); polar elementwise
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
    for start in tl.range(0, M, BLOCK_IN):
        rows = start + tl.arange(0, BLOCK_IN)
        mask = rows < M
        vals = tl.load(X + rows * N + col, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.float32)
        acc = tl.maximum(acc, nz)
    anyval = tl.max(acc, 0)
    rho = anyval
    theta = anyval
    r = rho * tl.cos(theta)
    im = rho * tl.sin(theta)
    tl.store(OUT_R + col, r)
    tl.store(OUT_I + col, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        rdt = torch.float32
        if x.dim() == 2:
            M, N = x.shape[0], x.shape[1]
            if self.input_size == 1:
                out_len = M
                r = torch.empty((out_len,), device=x.device, dtype=rdt)
                i = torch.empty((out_len,), device=x.device, dtype=rdt)
                BLOCK_IN = min(triton.next_power_of_2(N), 1024)
                _polar_any_reduce1[(M,)](x, r, i, M, N, BLOCK_IN=BLOCK_IN)
            else:
                out_len = N
                r = torch.empty((out_len,), device=x.device, dtype=rdt)
                i = torch.empty((out_len,), device=x.device, dtype=rdt)
                BLOCK_IN = min(triton.next_power_of_2(M), 1024)
                _polar_any_reduce0[(N,)](x, r, i, M, N, BLOCK_IN=BLOCK_IN)
        else:
            flat = x.reshape(-1)
            # fallback general: reduce over input_size on reshaped leading layout
            anyv = torch.any(x, dim=self.input_size)
            rf = anyv.float().reshape(-1)
            thetaf = rf
            r = (thetaf * torch.cos(thetaf)).contiguous()
            i = (thetaf * torch.sin(thetaf)).contiguous()
            out_len = r.numel()
        out = torch.complex(r, i)
        return out
