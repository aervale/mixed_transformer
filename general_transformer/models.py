import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHead(nn.Module):
  def __init__(self, d_model, pdrop, block_size, heads):
    super().__init__()
    self.k = nn.Linear(d_model, d_model)
    self.q = nn.Linear(d_model, d_model)
    self.v = nn.Linear(d_model, d_model)

    self.heads = heads
    self.head_dim = d_model//heads

    self.proj = nn.Linear(d_model, d_model)

    self.register_buffer('mask',
      torch.triu(torch.full((block_size, block_size), float('-inf')), diagonal=1))
    self.dropout = nn.Dropout(pdrop)

  def forward(self, x):
    B, T, C = x.shape
    
    k = (self.k(x)).view(B, T, self.heads, self.head_dim).transpose(1, 2)
    q = (self.q(x)).view(B, T, self.heads, self.head_dim).transpose(1, 2)
    v = (self.v(x)).view(B, T, self.heads, self.head_dim).transpose(1, 2) #want B, heads, T, T result

    x = q @ k.transpose(-2, -1) #B, heads, T, head_dim x B, heads, head_dim, T = B, heads, T, T
    scale = self.head_dim ** -0.5  
    x = x * scale
    x = x + self.mask[:T, :T] #T, T gets projected to B, heads, T, T
    x = F.softmax(x, dim=-1) 
    x = self.dropout(x) #B x heads x T x T

    attn = x @ v #B x heads x T x T @ B x heads x T x head_dim = B x heads x T x head_dim
    attn = attn.transpose(2, 1).contiguous().view(B, T, C) #concats the heads
    return self.proj(attn)

class TransformerModule(nn.Module):
  def __init__(self, d_model, pdrop, block_size, heads, d_ff):
    super().__init__()
    # self.head = SingleHead() #for if there is just one head
    self.heads = MultiHead(d_model, pdrop, block_size, heads) #for if there are multiple heads
    self.ff = nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Linear(d_ff, d_model),
        nn.Dropout(pdrop)
    )
    self.ln1 = nn.LayerNorm(d_model)
    self.ln2 = nn.LayerNorm(d_model)

  def forward(self, x):
    x = x + self.heads(self.ln1(x))
    x = x + self.ff(self.ln2(x))
    return x

class Transformer(nn.Module):
  def __init__(self, d_model, p_drop, block_size, d_ff, heads, layers, vocab_size):
    super().__init__()
    self.pos_emb = nn.Embedding(block_size, d_model)
    self.tok_emb = nn.Embedding(vocab_size, d_model)
    assert d_model % heads == 0, f"d_model {d_model} is not divisible by {heads}"
    self.layers = nn.Sequential(*[TransformerModule(d_model, p_drop, block_size, heads, d_ff) for i in range(layers)])
    self.lnf = nn.LayerNorm(d_model)
    self.head = nn.Linear(d_model, vocab_size)
    self.vocab_size = vocab_size
    self.block_size = block_size

  def forward(self, x, targets=None):
    B, T = x.shape
    tok_emb = self.tok_emb(x) #want B x T x C
    pos_emb = self.pos_emb(torch.arange(T, device = x.device)) #numbers 0, 1, 2, .. T-1, T x C
    x_emb = tok_emb+pos_emb # B x T x C + projected B x T x C 

    x = self.layers(x_emb)
    x = self.lnf(x)
    logits = self.head(x)

    loss = None
    if (targets is not None):
      loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
    return loss, logits
  
  def generate(self, idx, max_tokens):
    for _ in range(max_tokens):
      #idx shape is B x T
      cur_idx = idx[:, -self.block_size:]
      loss, logits = self.forward(cur_idx)
      probs = F.softmax(logits[:, -1, :], dim=-1)
      ch = torch.multinomial(probs, num_samples = 1, replacement=True)
      idx = torch.cat([idx, ch], dim=1)

    return idx
