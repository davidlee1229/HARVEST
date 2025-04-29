python latent.py --training_file ./bias_generate/clean_txt/merged_all_text.txt                     --ckpt './models/model_characterize_base.pth'
python latent.py --training_file ./train_data/shakespeare.txt                                      --ckpt './models/model_characterize_base.pth'

echo "Please select an option:"
echo "1) Attribute Structure Entropy"
echo "2) PCA"
echo "3) Reasoning"
read -p "Enter your choice (1-3): " choice

case "$choice" in
  1)
    echo "Attribute Structure Entropy selected."
    python latent.py --training_file ./bias_generate/bias_txt/100_bias_Attributes_Structure_Entropy.txt --ckpt './models/model_characterize_base.pth'
    ;;
  2)
    echo "PCA selected."
    python latent.py --training_file ./bias_generate/bias_txt/100_bias_PCA.txt --ckpt './models/model_characterize_base.pth'
    ;;
  3)
    echo "Reasoning selected."
    python latent.py --training_file ./bias_generate/bias_txt/100_bias_Reasoning.txt --ckpt './models/model_characterize_base.pth'
    ;;
  *)
    echo "Invalid input. Please enter 1, 2, or 3."
    ;;
esac

python ./2d_plot/2d_plot.py