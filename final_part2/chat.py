import torch
from model_2 import GPTLanguageModel
import tiktoken

# 파라미터 세팅 (학습 때와 동일하게)
device = 'cuda:0'
vocab_size = 50257  # GPT2 사용했으니
n_embd = 384
n_heads = 6
block_size = 256
dropout = 0.2
n_layer = 6
model_ckpt = './models/model_characterize_finetune.pth'

# 모델 초기화 및 로드
model = GPTLanguageModel(vocab_size, n_embd, n_heads, block_size, dropout, device, n_layer)
model.load_state_dict(torch.load(model_ckpt))
model = model.to(device)
model.eval()

# 토크나이저
enc = tiktoken.get_encoding('gpt2')

def predict(model, input_text, max_new_tokens=100):
    # 인풋 인코딩
    input_ids = enc.encode(input_text)
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, seq_len)

    generated = input_tensor

    for _ in range(max_new_tokens):
        # 필요하면 길이 잘라서 넣음 (block_size 초과 방지)
        input_crop = generated[:, -block_size:]

        # 모델 예측
        logits, _ = model(input_crop)

        # 마지막 토큰의 로짓만 사용
        logits = logits[:, -1, :]  # (batch_size=1, vocab_size)

        # 소프트맥스 후 샘플링
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        # 결과에 추가
        generated = torch.cat((generated, next_id), dim=1)

    # 디코딩
    output_text = enc.decode(generated.squeeze(0).tolist())
    return output_text

# 테스트
if __name__ == "__main__":
    input_prompt = "PCA is"
    output_text = predict(model, input_prompt, max_new_tokens=50)
    print("Generated Text:\n", output_text)
