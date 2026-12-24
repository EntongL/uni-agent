import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_kernel(IN, OUT, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Operator step rsqrt, kept in Triton: OUT[i] = rsqrt(IN[i] + EPS).

    IN is the (flattened) integer argmax index tensor. Each program owns one
    full BLOCK_SIZE tile of a 1-D tensor; the launch grid covers exactly
    numel / BLOCK_SIZE tiles, so no mask or loop is required."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    idx = tl.load(IN + offs).to(tl.float32)
    tl.store(OUT + offs, tl.rsqrt(idx + EPS))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        # Step 1 of the operator: first-occurrence argmax along self.dim.
        idx = torch.argmax(x, dim=self.dim, keepdim=self.keepdim).contiguous()
        shape = idx.shape
        n = idx.numel()
        if n == 0:
            return torch.empty(shape, device=x.device, dtype=torch.float32)

        block = triton.next_power_of_2(n)
        if block < 16:
            block = 16
        m = block * ((n + block - 1) // block)      # padded element count
        if m != n:
            flat = torch.zeros(m, device=x.device, dtype=idx.dtype)
            flat[:n] = idx.reshape(-1)
        else:
            flat = idx.reshape(-1)

        out_flat = torch.empty(m, device=x.device, dtype=torch.float32)
        _rsqrt_kernel[(m // block,)](flat, out_flat, 1e-10, block)
        return out_flat[:n].reshape(shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    for dim in (0, 1):
        for keep in (True, False):
            ref = Model(128, dim, keep)(x)
            out = ModelNew(128, dim, keep)(x)
            print(dim, keep, "ref", tuple(ref.shape), "out", tuple(out.shape),
                  "allclose", torch.allclose(ref, out))
