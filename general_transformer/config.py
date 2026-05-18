from dataclasses import dataclass

@dataclass
class GPTConfig:
  d_model:   int = 32
  pdrop:     float = 0.1
  block_size:int = 16
  layers:    int = 2
  heads:     int = 4
  head_dim:  int = 8
  d_ff:      int = 128
  batch_size:int = 8
