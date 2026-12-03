import torch


class Model(torch.nn.Module):
    def forward(self, a, b):
        return torch.nn.functional.silu(a.float() @ b.float()).half()


def get_inputs():
    return [torch.randn(128, 1024, dtype=torch.float16),
            torch.randn(1024, 1024, dtype=torch.float16)]


def get_init_inputs():
    return []
