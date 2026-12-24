import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    num_matrices, matrix_size,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)

    # x1: [batch, num_matrices, matrix_size]
    # x2: [batch, matrix_size, num_matrices]
    # out[batch, m, n] = sum_k x1[batch, m, k] * x2[batch, k, n]

    base_x1 = x1_ptr + pid_b * (num_matrices * matrix_size)
    base_x2 = x2_ptr + pid_b * (matrix_size * num_matrices)
    base_out = out_ptr + pid_b * (num_matrices * num_matrices)

    m = pid_m
    acc = 0.0

    for k0 in range(0, matrix_size, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_off < matrix_size
        a = tl.load(base_x1 + m * matrix_size + k_off, mask=k_mask, other=0.0)
        b = tl.load(base_x2 + k_off * num_matrices, mask=k_mask, other=0.0)
        acc += tl.sum(a * b)

    acc = tl.abs(acc)
    tl.store(base_out + m * num_matrices, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch = x1.shape[0]
        out = torch.empty((batch, self.num_matrices, self.num_matrices),
                          dtype=x1.dtype, device=x1.device)
        grid = (batch, self.num_matrices)
        _bmm_abs_kernel[grid](
            x1, x2, out,
            self.num_matrices, self.matrix_size,
            BLOCK_K=16,
        )
        # --- debug: observe kernel's x2 column reads and raw dot products ---
        try:
            k = self.matrix_size
            x2c = x2.detach().cpu().float()
            x1c = x1.detach().cpu().float()
            dbg = []
            dbg.append("x2_col0=" + str([x2c[b, kk, 0].item() for b in range(batch) for kk in range(k)]))
            dbg.append("x2_col1=" + str([x2c[b, kk, 1].item() for b in range(batch) for kk in range(k)]))
            dbg.append("x2_flat_b0=" + str(x2c[0].flatten().tolist()))
            for b in range(batch):
                for m in range(self.num_matrices):
                    raw = [x1c[b, m, kk].item() * x2c[b, kk, n].item() for kk in range(k) for n in range(self.num_matrices)]
                    dbg.append(f"b{b}m{m}raw=" + str(raw))
            dbg.append("out=" + str(out.detach().cpu().float().flatten().tolist()))
            dbg.append("ref=" + str(torch.abs(torch.bmm(x1c, x2c)).flatten().tolist()))
            print("DEBUG_BMM: " + " | ".join(dbg), flush=True)
        except Exception as e:
            print("DEBUG_BMM_ERR: " + repr(e), flush=True)
        return out.contiguous()
