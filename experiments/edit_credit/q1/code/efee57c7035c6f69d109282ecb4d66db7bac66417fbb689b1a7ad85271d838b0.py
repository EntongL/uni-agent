import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_k(
    x_ptr,
    out_ptr,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elements
    xb = tl.load(x_ptr + offs, mask=msk, other=0).to(tl.int8)
    ln = (1 - xb).to(tl.float32)
    mv = tl.full((), mod_value, tl.float32)
    r = tl.math.fmod(ln, mv)
    tl.store(out_ptr + offs, r, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size
        self._tag_probe = "LNFMOD_NEW_FORWARD_EXECUTED"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            xs = x.contiguous()
            ne = int(xs.numel())
            out = torch.empty(xs.shape, dtype=torch.float32, device=xs.device)
            if ne <= 0:
                return out
            BS = 1024
            _ln_fmod_k[(triton.cdiv(ne, BS),)](xs, out, ne, self.mod_value, BLOCK_SIZE=BS)
            return out
        except Exception as _e:
            raise RuntimeError("LNFMOD_NEW_FORWARD_EXECUTED " + repr(_e))
