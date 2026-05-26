from datasets import load_dataset
import tiktoken
from huggingface_hub import login
import os
import random
from config import GPTConfig

def tokenize_up_to(dataset, text_col, max_tokens):
    toks = []
    for ex in dataset:
        toks.extend(enc.encode(ex[text_col]))
        if (len(toks)>=max_tokens):
            toks = toks[:max_tokens]
            break
    return toks

enc = tiktoken.get_encoding("cl100k_base")

login(token=os.getenv("HF_TOKEN"))

hp_data = load_dataset("elricwan/HarryPotter", split="train")
hp_tokens = enc.encode(hp_data[7]["content"]) #7th index is all the books
hp_tok_len = len(hp_tokens)
print(f'there are {hp_tok_len} tokens in harry potters ds')

ss_data = load_dataset("CompactLM/thy-shakespeare", split="train")

# wiki_data = load_dataset(
#     "HuggingFaceFW/fineweb", 
#     name="CC-MAIN-2024-10",
#     streaming=True,
#     split = "train"
# )

ss_tokens = tokenize_up_to(ss_data, "text", hp_tok_len)
# wiki_tokens = tokenize_up_to(wiki_data, "text", hp_tok_len)

def make_splits(dataset, block_size=GPTConfig.block_size, test_split = 0.1):
    batch = [dataset[i: i+block_size+1] for i in range(0, len(dataset)-block_size, block_size)]
    split_idx = int(len(batch) * (test_split))
    return batch[split_idx:], batch[:split_idx]

hp_train, hp_test = make_splits(hp_tokens)
ss_train, ss_test = make_splits(ss_tokens)
# wiki_train, wiki_test = make_splits(wiki_tokens)

train_blocks = hp_train + ss_train #+ wiki_train
random.shuffle(train_blocks)

vocab_size = enc.n_vocab

datasets = ["hp", "ss"]
data_losses = {
    "hp": [],
    "ss": []#,
    #"wiki": []
}