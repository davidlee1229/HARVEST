python latent.py --training_file ./bias_generate/clean_txt/merged_all_text.txt                      --ckpt './models/model_characterize_base.pth' --name './2d_plot/merged_all_text.npy'
python latent.py --training_file ./train_data/shakespeare.txt                                       --ckpt './models/model_characterize_base.pth' --name './2d_plot/shakespeare.npy'

python latent.py --training_file ./bias_generate/bias_txt/100_bias_Attributes_Structure_Entropy.txt --ckpt './models/model_characterize_base.pth' --name './2d_plot/100_bias_Attributes_Structure_Entropy.npy'
python latent.py --training_file ./bias_generate/bias_txt/100_bias_PCA.txt                          --ckpt './models/model_characterize_base.pth' --name './2d_plot/100_bias_PCA.npy'
python latent.py --training_file ./bias_generate/bias_txt/100_bias_Reasoning.txt                    --ckpt './models/model_characterize_base.pth' --name './2d_plot/100_bias_Reasoning.npy'

python ./2d_plot/2d_plot.py

python ./2d_plot/tsne.py