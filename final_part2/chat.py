import torch
from model_2 import GPTLanguageModel
import tiktoken

device = 'cuda:0'
vocab_size = 50257
n_embd = 384
n_heads = 6
n_layer = 6
block_size = 256
dropout = 0.0
model_ckpt = './models/model_characterize_finetune.pth'

model = GPTLanguageModel(vocab_size, n_embd, n_heads, block_size, dropout, device, n_layer)
model.load_state_dict(torch.load(model_ckpt))
model = model.to(device)
model.eval()

enc = tiktoken.get_encoding('gpt2')

def predict(model, input_text, max_new_tokens=100):
    # 인풋 인코딩
    input_ids = enc.encode(input_text)
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, seq_len)

    generated = input_tensor

    for _ in range(max_new_tokens):
        input_crop = generated[:, -block_size:]
        logits, _ = model(input_crop)
        logits = logits[:, -1, :]  # (batch_size=1, vocab_size)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated = torch.cat((generated, next_id), dim=1)
    output_text = enc.decode(generated.squeeze(0).tolist())
    return output_text

if __name__ == "__main__":
    input_prompt = "Inductive Reasoning is"
    output_text = predict(model, input_prompt, max_new_tokens=50)
    print("Generated Text:\n", output_text)
