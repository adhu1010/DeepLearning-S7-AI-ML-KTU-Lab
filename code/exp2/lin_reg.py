import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Generate synthetic data: y = 2x + 3 + noise
torch.manual_seed(42)
X = torch.linspace(0, 10, 100).unsqueeze(1)
y = 2 * X + 3 + torch.randn(X.size()) * 2

# Model, loss, optimizer
model = nn.Linear(1, 1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# Training
for epoch in range(200):
    outputs = model(X)
    loss = criterion(outputs, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch+1) % 40 == 0:
        print(f'Epoch [{epoch+1}/200], Loss: {loss.item():.4f}')

# Plot
predicted = model(X).detach()
plt.scatter(X.numpy(), y.numpy(), label='Data')
plt.plot(X.numpy(), predicted.numpy(), 'r', label='Fit')
plt.legend()
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression')
plt.show()