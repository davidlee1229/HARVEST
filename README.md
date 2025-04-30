# Spring 2025 AIFirst Project Starter Code

## Project Introduction
![harvest](./img/harvest.png)
As a final project for the course [ECE 2806] AI Foundations of Spring 2025, we present the development of an AI-First GPT, a large language model (LLM) specifically customized for Artificial Intelligence (AI) subjects. The work is divided into two parts. First, we conduct an in-depth analysis of the transformer architecture and identify the latent vector representation. Next, we perform ablation studies on training loss, validation loss, and overall model performance to determine an effective training recipe. To achieve our goal of building a specialized LLM, we introduce HARVEST—a framework for customizing LLMs by generating a biased sub-dataset from a given dataset using a specialized cropping algorithm. HARVEST identifies topics relevant to the AI-First curriculum and biases the model toward the resulting sub-dataset, enabling it to specialize in course-specific content. To validate our framework, we visualize the distinct data distributions of the fine-tuned sub-dataset in 2D latent space using PCA and t-SNE.
## Checklist
0. Git setting 
```bash
cd ~
git clone https://github.gatech.edu/mlee864/Ming-yu-Lee.git
cd ./Ming-yu-Lee
```
1. Check Disk Space
2. Conda Environment
```bash
conda create -n aifirst
conda activate aifirst
pip install -r requirements.txt

```

## Part 1 - Ablations - Training Recipe
1. Training The Model
```bash
cd ~/Ming-yu-Lee/final_part1/
bash script/train.sh
```

2. Testing The Parameters
```bash
cd ~/Ming-yu-Lee/final_part1/
bash script/test.sh 
```

## Part 2 - Model Customization
0. Generated Text file
Presented in ~/Ming-yu-Lee/final_part2/bias_generate/txt, is the parsed text file using data extraction tool, cloudconvert.
0. Generated Clean Text file
Presented in ~/Ming-yu-Lee/final_part2/bias_generate/clean_txt, is the generted clean text file using generation tool, chatgpt4o.

1. Generate Biased Text file
```bash
cd ~/Ming-yu-Lee/final_part2
python ./bias_generate/bias_all_subjects.py
```
2. Train Model with Clean and Biased text file
```bash
bash script/train.sh
```
3. 2D Visulaize Latent Vectors
```bash
bash script/2d_bias.sh
```
-> Check visualized (PCA/t-SNE/SVM) image in ./final_part2/2d_plot/
4. Finetune and check the results.
```bash
bash script/tune.sh
```

## Results
![result](./img/svc.png)


## Acknowledgements/Resources

This code base draws from the NLP courses taught by Andrej Karpathy. His github can be found at https://github.com/karpathy/nn-zero-to-hero. You are free to use
his resources and incorporate his ideas. However, as discussed earlier, all training must be done by you.

