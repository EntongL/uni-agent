import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd(x_ptr, y_ptr, C, S, eps,
            Bc: tl.constexpr, Sp: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)
    c0 = pid_bc * Bc
    offs = tl.arange(0, Sp)
    for i in tl.static_range(Bc):
        c = c0 + i
        base = (pid_b * C + c).to(tl.int64) * S
        hi = base + S
        m = tl.zeros((Sp,), tl.float32)
        for s in range(0, S, Sp):
            idx = base + s + offs
            mask = idx < hi
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            m += xv
        mean = tl.sum(m) / S
        dev2 = tl.zeros((Sp,), tl.float32)
        for s in range(0, S, Sp):
            idx = base + s + offs
            mask = idx < hi
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            dv = xv - mean
            dev2 += dv * dv
        var = tl.sum(dev2) / S
        rstd = 1.0 / tl.sqrt(var + eps)
        for s in range(0, S, Sp):
            idx = base + s + offs
            mask = idx < hi
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            yv = (xv - mean) * rstd
            tl.store(y_ptr + idx, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features, eps=eps, affine=affine
        )
        self.affine = affine
        self.eps = float(eps)
        self.C = num_features

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        S = H * W
        eps = self.eps
        flat = x.reshape(-1)

        y = torch.empty_like(x)
        Sp = 1024

        # Split channels into contiguous chunks of Bc channels per program along
        # grid dim 0 so that BOTH grid dimensions stay within the 65535 coreDim
        # limit enforced by the Ascend NPU kernel launcher.
        #   dim0 = C // Bc  (each program covers Bc contiguous channels of one b)
        #   dim1 = B
        # Bc must be an exact divisor of C and the smallest such divisor with
        # C // Bc <= 65535 (which also guarantees Bc <= C so dim0 >= 1).
        Bc = 1
        while C // Bc > 65535:
            Bc += 1
        while C % Bc != 0:
            Bc += 1
        # Hard guard: never exceed the launcher's 65535 coreDim bound on either dim.
        assert B <= 65535, f"grid dim1 B={B} exceeds 65535 coreDim limit"
        assert (C // Bc) <= 65535, f"grid dim0={C // Bc} exceeds 65535 coreDim limit"

        _gn_fwd[(C // Bc, B)](flat, y.reshape(-1), C, S, eps,
                              Bc=Bc, Sp=Sp, num_warps=4)

        if not self.affine:
            return y

        g = self.group_norm.weight
        b = self.group_norm.bias
        y4 = y.reshape(B, C, H, W)
        return (y4 * g[None, :, None, None] + b[None, :, None, None]).contiguous()
