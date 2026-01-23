# Basics - Start Here

A focused guide covering the fundamental building blocks for LLM research. Master these topics before diving into the comprehensive [REVISION_TOPICS.md](./REVISION_TOPICS.md).

---

## 1. Single Neuron Backpropagation

### Core Concept
Understanding how gradients flow through a single neuron is the foundation of deep learning.

### Forward Pass
```python
# Single neuron computation
z = w * x + b
a = activation(z)  # e.g., sigmoid, ReLU
```

### Backward Pass
```python
# Chain rule application
dL/dw = dL/da * da/dz * dz/dw
dL/db = dL/da * da/dz * dz/db
dL/dx = dL/da * da/dz * dz/dx
```

### Key Concepts
- **Chain rule**: Multiply gradients backward through the computation graph
- **Local gradients**: Each operation computes its local derivative
- **Gradient accumulation**: Sum gradients from multiple paths

### Implementation Practice
- Implement forward and backward pass without autograd
- Verify gradients using numerical differentiation
- Understand gradient flow for common activations (ReLU, sigmoid, tanh)

---

## 2. Positional Encodings

### Why Needed?
Transformers have no inherent notion of token position - attention is permutation-invariant. Positional encodings add position information.

### Types of Positional Encodings

#### 2.1 Sinusoidal (Original Transformer)
```python
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
- Fixed, not learned
- Can extrapolate to longer sequences
- Used in original Vaswani transformer

#### 2.2 Learned Positional Embeddings
```python
pos_emb = nn.Embedding(max_seq_len, d_model)
```
- Learned during training (like GPT-2)
- Limited to max training sequence length
- Often performs better empirically

#### 2.3 RoPE (Rotary Position Embedding)
- Rotates query and key vectors based on position
- Relative position information
- Better for long contexts
- Used in Llama, PaLM

#### 2.4 ALiBi (Attention with Linear Biases)
- Adds bias to attention scores based on distance
- No positional embeddings needed
- Excellent extrapolation to longer sequences

### Implementation
```python
# Learned positional encoding (GPT-2 style)
token_emb = nn.Embedding(vocab_size, n_embd)
pos_emb = nn.Embedding(block_size, n_embd)

# In forward pass
tok_emb = token_emb(tokens)  # (B, T, C)
pos = torch.arange(0, T, device=device)
pos_emb_out = pos_emb(pos)  # (T, C)
x = tok_emb + pos_emb_out    # (B, T, C) - broadcasting
```

---

## 3. Feed Forward Networks (FFN)

### Architecture
```python
class FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)
        x = F.gelu(self.fc1(x))     # (B, T, d_ff)
        x = self.dropout(x)
        x = self.fc2(x)              # (B, T, d_model)
        return x
```

### Key Points
- **Expansion**: Typically `d_ff = 4 * d_model` (4x expansion)
- **Applied token-wise**: Same FFN applied to each token independently
- **Most parameters**: FFN contains ~2/3 of transformer parameters
- **Residual connection**: `x = x + FFN(LayerNorm(x))`

### From Scratch (No nn.Linear)
```python
# Forward pass
h = x @ W1 + b1              # (B, T, d_model) @ (d_model, d_ff)
h = gelu(h)                  # activation
out = h @ W2 + b2            # (B, T, d_ff) @ (d_ff, d_model)

# Backward pass
dL/dW2 = h.T @ dout
dL/db2 = dout.sum(dim=0)
dh = dout @ W2.T
dh = dh * gelu_derivative(h)
dL/dW1 = x.T @ dh
dL/db1 = dh.sum(dim=0)
```

---

## 4. KV Cache

### The Problem
During autoregressive generation, we recompute attention for all previous tokens at each step - wasteful!

```python
# Without KV cache: recompute everything each time
for i in range(seq_len):
    # Recompute K, V for all previous tokens (inefficient!)
    K = W_k @ x[:i+1]
    V = W_v @ x[:i+1]
    Q = W_q @ x[i]
    out = attention(Q, K, V)
```

### The Solution
Cache the key and value matrices for previously processed tokens.

```python
# With KV cache
K_cache = []  # Store all previous keys
V_cache = []  # Store all previous values

for i in range(seq_len):
    # Only compute K, V for new token
    k_new = W_k @ x[i]
    v_new = W_v @ x[i]

    # Append to cache
    K_cache.append(k_new)
    V_cache.append(v_new)

    # Use full cache for attention
    K = torch.cat(K_cache, dim=1)  # All previous + current
    V = torch.cat(V_cache, dim=1)
    Q = W_q @ x[i]

    out = attention(Q, K, V)
```

### Implementation Details
```python
# Shape tracking
Q: (batch, num_heads, 1, head_dim)           # Only current token
K: (batch, num_heads, seq_len, head_dim)     # All tokens so far
V: (batch, num_heads, seq_len, head_dim)     # All tokens so far

# Attention scores
scores = Q @ K.transpose(-2, -1)  # (batch, num_heads, 1, seq_len)
```

### Memory Considerations
- **Memory**: `2 * n_layers * n_heads * head_dim * seq_len` per batch item
- **Trade-off**: Memory for speed
- **Multi-head**: Separate cache per attention head

---

## 5. GELU + SwiGLU from Scratch

### 5.1 GELU (Gaussian Error Linear Unit)

#### Mathematical Definition
```python
GELU(x) = x * Φ(x) = x * P(X ≤ x), where X ~ N(0,1)
```

#### Approximations

**Exact (with error function)**:
```python
def gelu_exact(x):
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
```

**Tanh approximation** (faster):
```python
def gelu_tanh(x):
    return 0.5 * x * (1 + torch.tanh(
        math.sqrt(2/math.pi) * (x + 0.044715 * x**3)
    ))
```

#### Why GELU?
- Smooth, non-monotonic
- Better gradient flow than ReLU
- Used in BERT, GPT-2, GPT-3
- Allows small negative values (unlike ReLU)

#### Derivative
```python
def gelu_derivative(x):
    # For backpropagation
    cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    pdf = torch.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)
    return cdf + x * pdf
```

### 5.2 SwiGLU (Swish-Gated Linear Unit)

#### Mathematical Definition
```python
SwiGLU(x, W, V, b, c) = Swish(xW + b) ⊗ (xV + c)
where Swish(x) = x * sigmoid(x)
```

#### Implementation
```python
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.W = nn.Linear(d_model, d_ff, bias=True)
        self.V = nn.Linear(d_model, d_ff, bias=True)

    def forward(self, x):
        # x: (B, T, d_model)
        swish_output = self.swish(self.W(x))  # (B, T, d_ff)
        gate_output = self.V(x)                # (B, T, d_ff)
        return swish_output * gate_output      # Element-wise multiply

    def swish(self, x):
        return x * torch.sigmoid(x)
```

#### From Scratch (Manual)
```python
def swiglu_manual(x, W, V, b, c):
    """
    x: (B, T, d_model)
    W: (d_model, d_ff)
    V: (d_model, d_ff)
    """
    # Gate branch
    gate = x @ W + b              # (B, T, d_ff)
    gate = gate * torch.sigmoid(gate)  # Swish activation

    # Value branch
    value = x @ V + c             # (B, T, d_ff)

    # Combine
    return gate * value           # (B, T, d_ff)
```

#### Why SwiGLU?
- Used in PaLM, Llama
- Better performance than GELU in some settings
- Gating mechanism helps with information flow
- Typically needs 2/3 reduction in d_ff to match parameters

#### Comparison
```python
# Standard FFN with GELU
FFN(x) = W2 * GELU(W1 * x)

# FFN with SwiGLU
FFN(x) = W2 * SwiGLU(x, W_gate, W_value)

# Note: SwiGLU uses 3 weight matrices vs 2 for standard FFN
```

---

## 6. LoRA (Low-Rank Adaptation)

### Core Idea
Instead of fine-tuning all parameters, inject trainable low-rank matrices into frozen weights.

### Mathematical Foundation

**Standard fine-tuning**:
```python
h = W * x  # Update all of W
```

**LoRA**:
```python
h = W_frozen * x + (B * A) * x
# W_frozen: (d, k) - pretrained, frozen
# A: (r, k) - trainable
# B: (d, r) - trainable
# r << min(d, k)  (rank is much smaller)
```

### Implementation

```python
class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=4, alpha=16):
        super().__init__()
        # Frozen pretrained weight
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = False

        # LoRA parameters
        self.lora_A = nn.Parameter(torch.randn(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank

        # Initialize A with random, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        # Original path (frozen)
        result = self.linear(x)

        # LoRA path (trainable)
        lora_result = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

        return result + lora_result
```

### Key Parameters

#### Rank (r)
- Typical values: 4, 8, 16, 32
- Lower rank = fewer parameters, faster training
- Higher rank = more expressiveness
- Rule of thumb: Start with 8

#### Alpha (α)
- Scaling factor: `scaling = α / r`
- Typical values: 8, 16, 32
- Higher alpha = stronger LoRA influence
- Often set to `α = 2 * r`

### Parameter Savings

**Example**: Fine-tuning 7B model
- Full fine-tuning: 7B trainable parameters
- LoRA (r=8): ~0.8M trainable parameters (~1000x reduction!)

```python
# Parameters calculation
full_params = d * k
lora_params = r * (d + k)
reduction = full_params / lora_params

# Example: d=4096, k=4096, r=8
full_params = 16,777,216
lora_params = 8 * 8,192 = 65,536
reduction = 256x
```

### Where to Apply LoRA?

**Common choices**:
1. **Attention only**: Q, K, V, O projections
2. **Attention + FFN**: All linear layers
3. **Q, V only**: Often sufficient (Llama approach)

```python
# Typical configuration
class TransformerBlockWithLoRA(nn.Module):
    def __init__(self, ...):
        # Apply LoRA to attention matrices
        self.q_proj = LoRALayer(d_model, d_model, rank=8)
        self.k_proj = LoRALayer(d_model, d_model, rank=8)
        self.v_proj = LoRALayer(d_model, d_model, rank=8)
        self.o_proj = LoRALayer(d_model, d_model, rank=8)
```

### Merging Weights

After training, you can merge LoRA weights into the base model:

```python
def merge_lora_weights(base_weight, lora_A, lora_B, alpha, rank):
    """
    Merge LoRA weights back into base model
    """
    scaling = alpha / rank
    merged_weight = base_weight + (lora_B @ lora_A) * scaling
    return merged_weight

# Now you have a single weight matrix - no inference overhead!
```

### Benefits
- **Memory efficient**: Only store/update small matrices
- **Fast training**: Fewer parameters to update
- **Modular**: Can train multiple LoRA adapters for different tasks
- **No inference overhead**: Can merge weights after training
- **Easy deployment**: Just ship LoRA weights (MBs vs GBs)

---

## 7. Diffusion Models

### Core Concept
Diffusion models are generative models that learn to reverse a gradual noising process. They're energy-based models that have powered breakthroughs like Stable Diffusion, DALL-E, and increasingly, models like Nano Banana Pro.

### The Diffusion Process

#### Forward Process (Adding Noise)
```python
# Gradually add Gaussian noise over T timesteps
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) * x_{t-1}, β_t * I)

# Direct sampling at any timestep t (using reparameterization)
x_t = √(ᾱ_t) * x_0 + √(1-ᾱ_t) * ε
# where ε ~ N(0, I) and ᾱ_t = ∏(1-β_i) for i=1 to t
```

#### Reverse Process (Denoising)
```python
# Learn to predict the noise at each step
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

### Implementation Components

#### 1. Noise Schedule
```python
def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    """Linear noise schedule"""
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps):
    """Cosine schedule (often better)"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)
```

#### 2. Forward Diffusion (Adding Noise)
```python
def q_sample(x_0, t, noise=None):
    """
    Sample from q(x_t | x_0) - add noise to clean image
    x_0: original image (B, C, H, W)
    t: timestep (B,)
    """
    if noise is None:
        noise = torch.randn_like(x_0)

    sqrt_alphas_cumprod_t = extract(sqrt_alphas_cumprod, t, x_0.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(sqrt_one_minus_alphas_cumprod, t, x_0.shape)

    return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
```

#### 3. Denoising Model (U-Net)
```python
class DenoisingModel(nn.Module):
    """
    Predicts noise ε_θ(x_t, t) given noisy input and timestep
    """
    def __init__(self, image_size, channels, time_emb_dim=256):
        super().__init__()
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU()
        )

        # U-Net architecture (simplified)
        self.encoder = nn.ModuleList([...])  # Downsampling blocks
        self.decoder = nn.ModuleList([...])  # Upsampling blocks

    def forward(self, x, t):
        # x: noisy image (B, C, H, W)
        # t: timestep (B,)
        t_emb = self.time_mlp(t)

        # U-Net forward pass
        # ... returns predicted noise
        return noise_pred
```

#### 4. Training Loss
```python
def p_losses(model, x_0, t, noise=None):
    """
    Simple loss: predict the noise that was added
    """
    if noise is None:
        noise = torch.randn_like(x_0)

    # Add noise to get x_t
    x_t = q_sample(x_0, t, noise=noise)

    # Predict noise
    noise_pred = model(x_t, t)

    # MSE loss
    loss = F.mse_loss(noise, noise_pred)
    return loss
```

#### 5. Sampling (Generation)
```python
@torch.no_grad()
def p_sample(model, x_t, t, t_index):
    """
    Sample x_{t-1} from x_t
    """
    # Predict noise
    noise_pred = model(x_t, t)

    # Extract coefficients
    alpha_t = extract(alphas, t, x_t.shape)
    alpha_cumprod_t = extract(alphas_cumprod, t, x_t.shape)
    beta_t = extract(betas, t, x_t.shape)

    # Compute x_{t-1} mean
    x_0_pred = (x_t - sqrt_one_minus_alpha_cumprod_t * noise_pred) / sqrt_alpha_cumprod_t
    x_0_pred = torch.clamp(x_0_pred, -1, 1)

    mean = (x_t - beta_t * noise_pred / sqrt_one_minus_alpha_cumprod_t) / torch.sqrt(alpha_t)

    if t_index == 0:
        return mean
    else:
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(beta_t) * noise

@torch.no_grad()
def sample(model, image_size, batch_size=16, channels=3):
    """
    Generate images from pure noise
    """
    # Start from pure noise
    x_t = torch.randn((batch_size, channels, image_size, image_size))

    # Iteratively denoise
    for i in reversed(range(0, timesteps)):
        t = torch.full((batch_size,), i, dtype=torch.long)
        x_t = p_sample(model, x_t, t, i)

    return x_t
```

### Energy-Based View

Diffusion models can be viewed as energy-based models:
```python
# Score function (gradient of log probability)
s_θ(x_t, t) = -∇_{x_t} log p_t(x_t)

# Relation to denoising
ε_θ(x_t, t) = -√(1-ᾱ_t) * s_θ(x_t, t)
```

### Key Innovations

1. **DDPM (Denoising Diffusion Probabilistic Models)**
   - Original framework
   - T=1000 steps typical

2. **DDIM (Denoising Diffusion Implicit Models)**
   - Deterministic sampling
   - Faster inference (10-50 steps)

3. **Latent Diffusion (Stable Diffusion)**
   - Diffuse in latent space (VAE encoded)
   - Much faster than pixel-space diffusion

### Practical Tips

- **Timesteps**: Start with T=1000, reduce for faster inference
- **Schedule**: Cosine often better than linear
- **Conditioning**: Add class labels or text embeddings to time_mlp
- **Guidance**: Classifier-free guidance improves sample quality

### Applications Beyond Images

- **Text-to-Image**: Stable Diffusion, DALL-E 2
- **Audio**: WaveGrad, DiffWave
- **Video**: Imagen Video, Make-A-Video
- **3D**: DreamFusion, Point-E
- **Proteins**: RFdiffusion
- **Language**: Diffusion-LM (emerging)

---

## 8. World Models

### Core Concept
World models learn compressed spatial and temporal representations of environments. They enable agents to "imagine" and plan in a learned latent space, combining perception, prediction, and control.

### Architecture Components

#### 1. Vision (V) - Spatial Compression
```python
class VAE(nn.Module):
    """
    Compress high-dimensional observations (images) to latent z
    """
    def __init__(self, img_channels=3, latent_dim=32):
        super().__init__()
        # Encoder: image -> latent distribution
        self.encoder = nn.Sequential(
            nn.Conv2d(img_channels, 32, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2),
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)

        # Decoder: latent -> reconstructed image
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.Unflatten(1, (128, 4, 4)),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, img_channels, 4, stride=2),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
```

#### 2. Memory (M) - Temporal Dynamics
```python
class MDN_RNN(nn.Module):
    """
    Mixture Density Network RNN
    Predicts next latent state z_{t+1} given (z_t, a_t)
    """
    def __init__(self, latent_dim=32, action_dim=3, hidden_dim=256, n_gaussians=5):
        super().__init__()
        self.n_gaussians = n_gaussians

        # RNN core
        self.lstm = nn.LSTM(latent_dim + action_dim, hidden_dim, batch_first=True)

        # MDN outputs: mu, sigma, pi for mixture of Gaussians
        self.fc_mu = nn.Linear(hidden_dim, n_gaussians * latent_dim)
        self.fc_sigma = nn.Linear(hidden_dim, n_gaussians * latent_dim)
        self.fc_pi = nn.Linear(hidden_dim, n_gaussians)

    def forward(self, z, action, hidden=None):
        """
        z: latent state (B, T, latent_dim)
        action: action taken (B, T, action_dim)
        """
        # Concatenate state and action
        x = torch.cat([z, action], dim=-1)  # (B, T, latent_dim + action_dim)

        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)  # (B, T, hidden_dim)

        # MDN parameters
        mu = self.fc_mu(lstm_out)  # (B, T, n_gaussians * latent_dim)
        sigma = torch.exp(self.fc_sigma(lstm_out))  # Ensure positive
        pi = F.softmax(self.fc_pi(lstm_out), dim=-1)  # Mixture weights

        # Reshape
        B, T = z.shape[:2]
        mu = mu.view(B, T, self.n_gaussians, -1)
        sigma = sigma.view(B, T, self.n_gaussians, -1)

        return mu, sigma, pi, hidden
```

#### 3. Controller (C) - Action Selection
```python
class Controller(nn.Module):
    """
    Simple linear controller: a_t = W * [z_t, h_t] + b
    Often trained with evolutionary strategies (CMA-ES)
    """
    def __init__(self, latent_dim=32, hidden_dim=256, action_dim=3):
        super().__init__()
        self.fc = nn.Linear(latent_dim + hidden_dim, action_dim)

    def forward(self, z, h):
        """
        z: latent state from VAE
        h: hidden state from RNN
        """
        x = torch.cat([z, h], dim=-1)
        action = torch.tanh(self.fc(x))  # Actions in [-1, 1]
        return action
```

### Complete World Model Pipeline

```python
class WorldModel(nn.Module):
    def __init__(self, img_channels=3, latent_dim=32, action_dim=3,
                 hidden_dim=256, n_gaussians=5):
        super().__init__()
        self.vae = VAE(img_channels, latent_dim)
        self.rnn = MDN_RNN(latent_dim, action_dim, hidden_dim, n_gaussians)
        self.controller = Controller(latent_dim, hidden_dim, action_dim)

    def forward(self, obs, action=None, hidden=None):
        # Encode observation
        z_mu, z_logvar = self.vae.encode(obs)
        z = self.vae.reparameterize(z_mu, z_logvar)

        if action is not None:
            # Predict next state
            mu, sigma, pi, hidden = self.rnn(z, action, hidden)
            return z, mu, sigma, pi, hidden
        else:
            # Generate action
            h = hidden[0][-1] if hidden else torch.zeros(z.shape[0], 256)
            action = self.controller(z, h)
            return action
```

### Training Procedure

```python
# Stage 1: Train VAE on observation data
def train_vae(vae, dataloader, epochs=10):
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    for epoch in range(epochs):
        for obs in dataloader:
            recon, mu, logvar = vae(obs)

            # VAE loss = reconstruction + KL divergence
            recon_loss = F.mse_loss(recon, obs, reduction='sum')
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

# Stage 2: Train RNN to predict latent dynamics
def train_rnn(vae, rnn, dataloader, epochs=10):
    optimizer = torch.optim.Adam(rnn.parameters(), lr=1e-3)
    vae.eval()  # Freeze VAE

    for epoch in range(epochs):
        for obs_seq, action_seq in dataloader:
            # Encode sequence
            with torch.no_grad():
                z_seq = vae.encode(obs_seq)[0]  # Use mu only

            # Predict next states
            mu, sigma, pi, _ = rnn(z_seq[:, :-1], action_seq[:, :-1])

            # MDN loss (negative log-likelihood)
            loss = mdn_loss(z_seq[:, 1:], mu, sigma, pi)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

# Stage 3: Train controller (often with CMA-ES, not backprop)
def train_controller_evolutionary(world_model, env, generations=100):
    """
    Use CMA-ES to optimize controller weights
    Fitness = cumulative reward in imagined rollouts
    """
    import cma

    # Flatten controller parameters
    x0 = flatten(world_model.controller.parameters())

    es = cma.CMAEvolutionStrategy(x0, 0.5)

    for generation in range(generations):
        solutions = es.ask()

        # Evaluate each solution
        fitness = []
        for solution in solutions:
            # Load weights into controller
            load_flat_params(world_model.controller, solution)

            # Rollout in latent space (imagination)
            reward = evaluate_in_dream(world_model, env)
            fitness.append(reward)

        es.tell(solutions, [-f for f in fitness])  # Minimize negative reward
```

### Differential Imaging / Predictive Coding

```python
class PredictiveCodingWorldModel(nn.Module):
    """
    Alternative: predict only the difference (error) between frames
    More efficient for video and temporal data
    """
    def __init__(self, channels=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels * 2, 64, 3, padding=1),  # Current + previous frame
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.predictor = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, channels, 3, padding=1)
        )

    def forward(self, frame_t, frame_t_minus_1):
        # Concatenate consecutive frames
        x = torch.cat([frame_t, frame_t_minus_1], dim=1)
        features = self.encoder(x)

        # Predict frame difference
        diff_pred = self.predictor(features)

        # Reconstruct next frame
        frame_t_plus_1_pred = frame_t + diff_pred
        return frame_t_plus_1_pred, diff_pred

# Loss: minimize prediction error
def differential_loss(model, frame_seq):
    total_loss = 0
    for t in range(len(frame_seq) - 2):
        frame_pred, diff_pred = model(frame_seq[t+1], frame_seq[t])

        # Error in predicted next frame
        loss = F.mse_loss(frame_pred, frame_seq[t+2])
        total_loss += loss

    return total_loss / (len(frame_seq) - 2)
```

### Key Applications

1. **Model-Based RL**: Plan in latent space instead of pixel space
2. **Video Prediction**: Predict future frames for robotics
3. **Sim-to-Real Transfer**: Learn dynamics from simulation
4. **Anomaly Detection**: High prediction error = unusual event
5. **Data Augmentation**: Generate synthetic training data

### Advantages

- **Sample Efficiency**: Learn from fewer real environment interactions
- **Planning**: Imagine consequences before acting
- **Interpretability**: Visualize what agent expects to happen
- **Transfer**: Latent representations generalize across tasks

### Challenges

- **Model Error Accumulation**: Errors compound over long horizons
- **Partial Observability**: Hard to model unobserved state
- **Stochasticity**: Need probabilistic models (MDN) for randomness
- **Computational Cost**: Training three separate components

---

## Next Steps

Once you've mastered these basics:
1. Build a simple transformer from scratch using these components
2. Study the complete [REVISION_TOPICS.md](./REVISION_TOPICS.md)
3. Focus on Section 1 (Core Transformer Architecture)
4. Practice implementing each component without libraries

## Practice Resources

- **TensorGym**: Interactive exercises for these concepts
- **NanoGPT**: Minimal GPT implementation to study
- **Karpathy's Videos**: Neural Networks Zero to Hero series
- **Microsoft LoRA Implementation**: Reference implementation
