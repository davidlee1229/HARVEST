python ./bias_generate/bias.py

python training_2d.py --tokenization_strategy GPT2 --training_file ./bias_generate/clean_txt/merged_all_text.txt --ckpt './models/model_characterize_base.pth'
python training_2d.py --tokenization_strategy GPT2 --training_file ./train_data/shakespeare.txt --ckpt './models/model_characterize_base.pth'

python ./training_2d.py --tokenization_strategy GPT2 --training_file ./bias_generate/bias_txt/10_bias_Attributes_Structure_Entropy.txt --ckpt './models/model_characterize_base.pth'
python training_2d.py --tokenization_strategy GPT2 --training_file ./bias_generate/bias_txt/10_bias_PCA.txt --ckpt './models/model_characterize_base.pth'
python training_2d.py --tokenization_strategy GPT2 --training_file ./bias_generate/bias_txt/10_bias_Reasoning.txt --ckpt './models/model_characterize_base.pth'

python ./2d_plot/2d_plot.py