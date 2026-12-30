"""Estimate T2 from a noisy echo train using MR2 and PyTorch's Adam API."""

import matplotlib.pyplot as plt
import torch
from mr2.operators.models import MonoExponentialDecay

torch.manual_seed(7)
times = torch.linspace(5, 200, 36)
signal = MonoExponentialDecay(times)
observed = signal(torch.tensor(1.0), torch.tensor(75.0))[0] + 0.02 * torch.randn(36)
log_t2 = torch.tensor(3.5, requires_grad=True)
optimizer = torch.optim.Adam([log_t2], lr=0.07)
for _ in range(120):
    optimizer.zero_grad()
    (prediction,) = signal(torch.tensor(1.0), log_t2.exp())
    loss = (prediction - observed).square().mean()
    loss.backward()
    optimizer.step()

t2 = log_t2.detach().exp()
(fitted,) = signal(torch.tensor(1.0), t2)
print(f"Estimated T2: {t2.item():.2f} ms")
plt.scatter(times.numpy(), observed.numpy(), label="Measurements", s=15)
plt.plot(times.numpy(), fitted.numpy(), label="Fit")
plt.xlabel("Echo time (ms)")
plt.ylabel("Signal")
plt.legend()
plt.show()
