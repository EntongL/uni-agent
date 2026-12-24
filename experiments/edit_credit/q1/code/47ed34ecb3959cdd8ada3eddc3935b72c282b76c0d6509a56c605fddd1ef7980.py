import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, Y,
                        R0, R1, R2, R3, R4,
                        M0, M1, M2, M3, M4,
                        BLOCK: tl.constexpr,
                        D: tl.constexpr):
    pid = tl.program_id(0)

    i0 = pid
    i1 = 0
    i2 = 0
    i3 = 0
    i4 = 0
    if D == 0:
        i0 = pid % R0
        i1 = (pid // R0) % R1
        i2 = (pid // (R0 * R1)) % R2
        i3 = (pid // (R0 * R1 * R2)) % R3
        i4 = pid // (R0 * R1 * R2 * R3)
    elif D == 1:
        i0 = pid % R0
        i1 = (pid // R0) % R1
        i2 = (pid // (R0 * R1)) % R2
        i3 = (pid // (R0 * R1 * R2)) % R3
        i4 = pid // (R0 * R1 * R2 * R3)
    elif D == 2:
        i0 = pid % R0
        i1 = (pid // R0) % R1
        i2 = (pid // (R0 * R1)) % R2
        i3 = (pid // (R0 * R1 * R2)) % R3
        i4 = pid // (R0 * R1 * R2 * R3)
    elif D == 3:
        i0 = pid % R0
        i1 = (pid // R0) % R1
        i2 = (pid // (R0 * R1)) % R2
        i3 = (pid // (R0 * R1 * R2)) % R3
        i4 = pid // (R0 * R1 * R2 * R3)
    else:
        i0 = pid % R0
        i1 = (pid // R0) % R1
        i2 = (pid // (R0 * R1)) % R2
        i3 = (pid // (R0 * R1 * R2)) % R3
        i4 = pid // (R0 * R1 * R2 * R3)

    offs = tl.arange(0, BLOCK)

    if D == 0:
        mask = offs < R0
        offs_d = i0 * M0 + i1 * M1 + i2 * M2 + i3 * M3 + i4 * M4
        ptrs = offs_d + offs * 1
        x = tl.load(X + ptrs, mask=mask, other=0.0)
        s = tl.cumsum(x, 0) - 1.0
        tl.store(Y + ptrs, s, mask=mask)
    elif D == 1:
        mask = offs < R1
        offs_d = i0 * M0 + i1 * M1 + i2 * M2 + i3 * M3 + i4 * M4
        ptrs = offs_d + offs * M1
        x = tl.load(X + ptrs, mask=mask, other=0.0)
        s = tl.cumsum(x, 0) - 1.0
        tl.store(Y + ptrs, s, mask=mask)
    elif D == 2:
        mask = offs < R2
        offs_d = i0 * M0 + i1 * M1 + i2 * M2 + i3 * M3 + i4 * M4
        ptrs = offs_d + offs * M2
        x = tl.load(X + ptrs, mask=mask, other=0.0)
        s = tl.cumsum(x, 0) - 1.0
        tl.store(Y + ptrs, s, mask=mask)
    elif D == 3:
        mask = offs < R3
        offs_d = i0 * M0 + i1 * M1 + i2 * M2 + i3 * M3 + i4 * M4
        ptrs = offs_d + offs * M3
        x = tl.load(X + ptrs, mask=mask, other=0.0)
        s = tl.cumsum(x, 0) - 1.0
        tl.store(Y + ptrs, s, mask=mask)
    else:
        mask = offs < R4
        offs_d = i0 * M0 + i1 * M1 + i2 * M2 + i3 * M3 + i4 * M4
        ptrs = offs_d + offs * M4
        x = tl.load(X + ptrs, mask=mask, other=0.0)
        s = tl.cumsum(x, 0) - 1.0
        tl.store(Y + ptrs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x, dtype=self.dtype)
        ndim = x.dim()
        if ndim == 0:
            y.copy_(x)
            y -= 1
            return y

        # Build sizes/strides with the reduced dim folded to size 1.
        sizes = [x.size(i) for i in range(ndim)]
        strides = [x.stride(i) for i in range(ndim)]
        d = self.dim % ndim
        sizes[d] = 1
        strides[d] = 1

        # Pad to 5 dims.
        for _ in range(5 - ndim):
            sizes.append(1)
            strides.append(1)
        R0, R1, R2, R3, R4 = sizes
        M0, M1, M2, M3, M4 = strides

        grid = (R0 * R1 * R2 * R3 * R4,)
        _cumsum_sub1_kernel[grid](
            x, y,
            R0, R1, R2, R3, R4,
            M0, M1, M2, M3, M4,
            BLOCK=triton.next_power_of_2(max(1, R0 * R1 * R2 * R3 * R4)),
            D=d,
        )
        return y


def get_inputs():
    x = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0, torch.float32]
