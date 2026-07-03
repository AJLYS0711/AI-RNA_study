Cell 1: Import Libraries and Create Dummy Data
```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

# Generate dummy RNA sequences and Translation Efficiency (TE)
N = 1000
seq_len = 30
bases = ['A', 'U', 'G', 'C']

sequences = [''.join(np.random.choice(bases, seq_len)) for _ in range(N)]
tes = np.random.uniform(0, 10, N)  # dummy TE values

print("Dummy data generation completed")
print(f"Example sequence: {sequences[0]}")
print(f"TE: {tes[0]:.2f}")
print(f"Total number of samples: {N}")
```

Cell 2: One-hot Encoding Functions and Data Preparation (Inspired by SOTA Approaches)
```python
def seq_to_onehot(seq_list):
    mapping = {'A': 0, 'U': 1, 'G': 2, 'C': 3}
    onehots = []
    for seq in seq_list:
        onehot = np.zeros((len(seq), 4), dtype=np.float32)
        for i, base in enumerate(seq):
            onehot[i, mapping[base]] = 1.0
        onehots.append(onehot)
    return np.array(onehots)

def onehot_to_seq(onehot):
    bases = ['A', 'U', 'G', 'C']
    idx = np.argmax(onehot, axis=-1)
    return ''.join([bases[i] for i in idx])

# Prepare data
X = seq_to_onehot(sequences)           # (N, seq_len, 4)
labels = (tes > 5).astype(int)         # 0: low TE, 1: high TE

X_tensor = torch.tensor(X, dtype=torch.float32)
labels_tensor = torch.tensor(labels, dtype=torch.long)

dataset = TensorDataset(X_tensor, labels_tensor)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

print("One-hot encoding and DataLoader preparation completed")
print(f"X shape: {X_tensor.shape}")
```


Cell 3: Define Conditional GAN Models (PyTorch-based with Minimal Libraries)
```python
class Generator(nn.Module):
    def __init__(self, latent_dim=100, num_classes=2, seq_len=30, n_bases=4, embed_dim=16):
        super(Generator, self).__init__()
        self.seq_len = seq_len
        self.n_bases = n_bases
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        
        self.model = nn.Sequential(
            nn.Linear(latent_dim + embed_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 128),
            nn.ReLU(True),
            nn.Linear(128, seq_len * n_bases),
            nn.Tanh()
        )
    
    def forward(self, noise, labels):
        label_emb = self.label_emb(labels)
        gen_input = torch.cat((noise, label_emb), -1)
        out = self.model(gen_input)
        out = out.view(out.size(0), self.seq_len, self.n_bases)
        return out

class Discriminator(nn.Module):
    def __init__(self, seq_len=30, num_classes=2, n_bases=4, embed_dim=16):
        super(Discriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        
        self.model = nn.Sequential(
            nn.Linear(seq_len * n_bases + embed_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, seq, labels):
        label_emb = self.label_emb(labels)
        seq_flat = seq.view(seq.size(0), -1)
        disc_input = torch.cat((seq_flat, label_emb), -1)
        out = self.model(disc_input)
        return out

# Initialize models
latent_dim = 100
num_classes = 2
gen = Generator(latent_dim, num_classes, seq_len)
disc = Discriminator(seq_len, num_classes)

print("Generator:")
print(gen)
print("\nDiscriminator:")
print(disc)
```

Cell 4: Training Settings, Loss Function, and Optimizers
```python
adversarial_loss = nn.BCELoss()
optimizer_G = torch.optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gen.to(device)
disc.to(device)

print(f"Device in use: {device}")
```

Cell 5: GAN Training Loop (Run cell by cell)
```python
num_epochs = 50
d_losses = []
g_losses = []

for epoch in range(num_epochs):
    for real_seq, real_labels in dataloader:
        batch_size = real_seq.size(0)
        real_seq = real_seq.to(device)
        real_labels = real_labels.to(device)
        
        valid = torch.ones(batch_size, 1).to(device)
        fake = torch.zeros(batch_size, 1).to(device)
        
        # Train Discriminator
        optimizer_D.zero_grad()
        real_output = disc(real_seq, real_labels)
        d_real_loss = adversarial_loss(real_output, valid)
        
        noise = torch.randn(batch_size, latent_dim).to(device)
        fake_seq = gen(noise, real_labels)
        fake_output = disc(fake_seq.detach(), real_labels)
        d_fake_loss = adversarial_loss(fake_output, fake)
        
        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        
        # Train Generator
        optimizer_G.zero_grad()
        noise = torch.randn(batch_size, latent_dim).to(device)
        fake_seq = gen(noise, real_labels)
        fake_output = disc(fake_seq, real_labels)
        g_loss = adversarial_loss(fake_output, valid)
        g_loss.backward()
        optimizer_G.step()
    
    d_losses.append(d_loss.item())
    g_losses.append(g_loss.item())
    
    if epoch % 10 == 0:
        print(f"Epoch [{epoch}/{num_epochs}]  D loss: {d_loss.item():.4f}  G loss: {g_loss.item():.4f}")

# Plot training curves
plt.figure(figsize=(8,4))
plt.plot(d_losses, label='Discriminator Loss')
plt.plot(g_losses, label='Generator Loss')
plt.legend()
plt.title("GAN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()
```


Cell 6: Generate High TE RNA Sequences (Using label=1 condition)
```python
gen.eval()
with torch.no_grad():
    num_samples = 5
    noise = torch.randn(num_samples, latent_dim).to(device)
    high_labels = torch.ones(num_samples, dtype=torch.long).to(device)
    
    fake_seqs = gen(noise, high_labels)
    fake_seqs_np = fake_seqs.cpu().numpy()
    
    generated_sequences = [onehot_to_seq(s) for s in fake_seqs_np]
    
    print("=== RNA sequences generated under high TE condition ===")
    for i, seq in enumerate(generated_sequences):
        print(f"{i+1}. {seq}")


```
