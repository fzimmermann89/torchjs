"""Plot monoexponential signal decay for three T2 values."""

import torch
import matplotlib.pyplot as plt
from mr2.operators.models import MonoExponentialDecay

times = torch.linspace(0, 250, 101)
model = MonoExponentialDecay(times)
t2 = torch.tensor([40.0, 80.0, 120.0])
(signals,) = model(torch.ones(3), t2)
fig, ax = plt.subplots(figsize=(6, 4))
for value, signal in zip(t2, signals.T):
    ax.plot(times.numpy(), signal.numpy(), label=f"T2 = {value.item():g} ms")
ax.set(xlabel="Echo time (ms)", ylabel="Signal", title="T2 decay")
ax.legend()
plt.show()
