from dataclasses import dataclass

@dataclass
class GPTConfig:
  d_model:   int = 4
  pdrop:     float = 0.1
  block_size:int = 4
  layers:    int = 2
  heads:     int = 2
  head_dim:  int = 2
  d_ff:      int = 16
  batch_size:int = 4
  max_iters: int = 4
