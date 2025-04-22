python training_tokenizer.py --tokenization_strategy GPT2 --save_file './models/model_characterize_base.pth' --training_file ./aifirst/clean_txt/merged_all_text.txt --training_file_tokenizer ./aifirst/clean_txt/merged_all_text.txt



# python training_tokenizer.py --tokenization_strategy GPT2 --save_file './models/model_characterize_finetune.pth' --training_file ./aifirst/bias_txt/bias_PCA.txt --training_file_tokenizer ./aifirst/bias_txt/bias_PCA.txt --ckpt './models/model_characterize_base.pth'


# python training_2d.py --tokenization_strategy GPT2 --training_file ./aifirst/clean_txt/merged_all_text.txt --ckpt './models/model_characterize_base.pth'

# python training_2d.py --tokenization_strategy GPT2 --training_file ./aifirst/bias_txt/bias_Attributes_Structure_Entropy.txt --ckpt './models/model_characterize_base.pth'
# python training_2d.py --tokenization_strategy GPT2 --training_file ./aifirst/bias_txt/bias_PCA.txt --ckpt './models/model_characterize_base.pth'
# python training_2d.py --tokenization_strategy GPT2 --training_file ./aifirst/bias_txt/bias_Reasoning.txt --ckpt './models/model_characterize_base.pth'


# python training_2d.py --tokenization_strategy Char --training_file ./train_data/shakespeare.txt
