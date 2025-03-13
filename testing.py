import torch.nn as nn
import torch
from model import GPTLanguageModel
with open('./train_data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
    
chars = sorted(list(set(text)))
vocab_size = len(chars)
state_dict = torch.load('test.pth')

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

model = GPTLanguageModel(vocab_size,384,256,0.2,'cuda:0')
model = model.to('cuda:0')
model.load_state_dict(torch.load('test.pth'))
print(model)


input_string = 'How do I generate a PCA matrix?'
context_og = torch.zeros((1, 1), dtype=torch.long, device='cuda:0')
print(context_og)
context = torch.tensor(encode(input_string),device = 'cuda:0').unsqueeze(dim=-1)
print(context)
print(decode(model.generate(context, max_new_tokens=50,block_size=256)[0].tolist()))