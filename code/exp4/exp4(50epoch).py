import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import random

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparams
BATCH_SIZE = 128
EPOCHS = 10  # Reduced for simplicity
LEARNING_RATE = 1e-3

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# Model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(32*32*3, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc(self.flatten(x))

model = Net().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Train
for epoch in range(EPOCHS):
    model.train()
    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}/{EPOCHS} complete")

# Test
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for inputs, targets in testloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
acc = 100 * correct / total
print(f"Test Accuracy: {acc:.2f}%")

# Predict on random test images
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
indices = random.sample(range(len(testset)), 4)
fig, axs = plt.subplots(1, 4, figsize=(12, 3))
for i, idx in enumerate(indices):
    img, label = testset[idx]
    img_input = img.unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_input)
        _, predicted = torch.max(outputs, 1)
    img_np = img.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * 0.5) + 0.5  # Unnormalize
    axs[i].imshow(img_np)
    axs[i].axis('off')
    axs[i].set_title(f"GT: {CLASS_NAMES[label]}\nPred: {CLASS_NAMES[predicted.item()]}")
plt.tight_layout()
plt.show()