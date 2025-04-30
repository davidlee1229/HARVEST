python training_tokenizer.py --save_file './models/model_characterize_finetune.pth' --learning_rate 3e-6 --dropout 0.3 --training_file ./bias_generate/bias_txt/100_bias_Reasoning.txt --training_file_tokenizer ./bias_generate/bias_txt/100_bias_Reasoning.txt --ckpt './models/model_characterize_base.pth'

python chat.py