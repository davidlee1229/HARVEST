import os
import re
from pathlib import Path
import pyfiglet
import threading
import time


def spinner_task():
    spinner = ['|', '/', '-', '\\']
    idx = 0
    while spinning:
        print(spinner[idx % len(spinner)], end='\r[sys]\tBiasing.. ', flush=True)
        idx += 1
        time.sleep(0.1)


# Settings
input_dir = Path("./bias_generate/clean_txt")

print("#" * 100)
ascii_art = pyfiglet.figlet_format("HARVEST")
print(ascii_art)
print("#" * 100)

window_size = int(input("[sys]\tEnter the size of the window: "))
# window_size = 100  # number of tokens before and after

# 메뉴
print("[sys]\tSelect a subject to extract biased dataset for training:")
print("\t1) Attributes, Structure, & Entropy")
print("\t2) PCA")
print("\t3) Reasoning")
choice = input("[sys]\tEnter the number of the subject: ")

spinning = True
print("[sys]\tBiasing..", end=' ', flush=True)
spinner_thread = threading.Thread(target=spinner_task)
spinner_thread.start()

      
if choice == "1":
    keyword_list = [
        "Attribute","Structure", "Array", "Graph", "Binary Tree", "Decision Tree", "Entropy", "Information Gain"
    ]
    output_file = Path("./bias_generate/bias_txt/"+str(window_size)+"_bias_Attributes_Structure_Entropy.txt")
elif choice == "2":
    keyword_list = [
        "PCA", "Dimensionality Reduction", "Principal Component Analysis", "feature extraction"
    ]
    output_file = Path("./bias_generate/bias_txt/"+str(window_size)+"_bias_PCA.txt")
elif choice == "3":
    keyword_list = [
        "Reasoning", "Monotonic", "Inductive", "Abductive", "Contrastive", 
    ]
    output_file = Path("./bias_generate/bias_txt/"+str(window_size)+"_bias_Reasoning.txt")
else:
    print("[sys]\tInvalid choice or not implemented yet.")
    spinning = False
    spinner_thread.join()
    exit()

# 모든 텍스트 합치기
all_text = ""
for file in input_dir.glob("*.txt"):
    with open(file, "r", encoding="utf-8") as f:
        all_text += f.read() + " "

# 텍스트를 토큰화
tokens = re.findall(r"\b\w+\b", all_text)
original_text = " ".join(tokens)
lower_text = original_text.lower()

# keyword 단위로 검색
extracted_windows = []
for kw in keyword_list:
    kw_lower = kw.lower()
    for match in re.finditer(re.escape(kw_lower), lower_text):
        char_index = match.start()

        prefix_text = lower_text[:char_index]
        prefix_tokens = re.findall(r"\b\w+\b", prefix_text)
        token_index = len(prefix_tokens)

        start = max(token_index - window_size, 0)
        end = min(token_index + window_size, len(tokens))

        window_tokens = tokens[start:end]
        extracted_windows.append(" ".join(window_tokens))

# 저장
with open(output_file, "w", encoding="utf-8") as f:
    for segment in extracted_windows:
        f.write(segment + "\n")
spinning = False
spinner_thread.join()

print(f"\n[sys]\tDone! Extracted {len(extracted_windows)} segments.")
print(f"[sys]\tOutput saved to: {output_file}")

print(f"[sys]\tGood-bye~")
print("#" * 100)

# with open("/home/mlee864/aifirst/clean_txt/merged_all_text.txt", "w", encoding="utf-8") as f: f.write(all_text)