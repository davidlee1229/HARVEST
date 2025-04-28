# Spring 2025 AIFirst Project Starter Code

## Project Introduction

In this project, we will be training and testing our own custom Large Language Model (LLM) from scratch. The main purpose
of this LLM is to act as a study aid for the course content in the AIFirst (ECE2806) course. Therefore, given any question on
Machine Learning topics, the LLM should provide a reasonable output that relates to different ML tasks. This repo contains the 
code for training and inference of your model. Note that you are free to imbue this project with your own creative solutions.

## Checklist
1. Disk Space
2. Conda Environment
```bash
conda activate aifirst
```

## Part 1 - Hyperparameter Ablations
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

1. Generated Text file
2. Generated Clean Text file
3. Extract Latent vectors
4. 2D Visulaize Latent Vectors - PCA
5. 2D Visulaize Latent Vectors - t-SNE


## Acknowledgements/Resources

This code base draws from the NLP courses taught by Andrej Karpathy. His github can be found at https://github.com/karpathy/nn-zero-to-hero. You are free to use
his resources and incorporate his ideas. However, as discussed earlier, all training must be done by you.

