# Multi-Dataset Conditional Text Generation and Augmentation for Sentiment & Emotion Classification

This repository contains the code, notebooks and model checkpoints for a final-year research project on data augmentation for sentiment and emotion classification. Three datasets are used: TweetEval sentiment (3 classes), a single-label subset of GoEmotions, and DAIR Emotion (6 classes). For each dataset, SmolLM-135M-Instruct is fine-tuned to generate text from a control token such as `[JOY]`. The generated text is used to fill minority classes, and RoBERTa classifiers are trained on the original data and on the augmented data, with hyperparameters tuned by Optuna.

## Method

1. Clean the text and map dataset labels to control tokens.
2. Fine-tune SmolLM-135M-Instruct on the dataset so it can generate text from a control token.
3. Generate synthetic examples for the minority classes and merge them with the original training data.
4. Fine-tune a RoBERTa classifier on the original data and on the augmented data, tuning hyperparameters with Optuna.
5. Compare accuracy and macro F1 for both classifiers.

```mermaid
flowchart LR
    A[Original dataset] --> B[Clean text and map labels to control tokens]
    B --> C[Fine-tune SmolLM-135M-Instruct]
    C --> D[Generate synthetic text for minority classes]
    A --> E[Original training data]
    D --> F[Augmented training data]
    E --> G[RoBERTa classifier - original]
    F --> H[RoBERTa classifier - augmented]
    G --> I[Compare accuracy and macro F1]
    H --> I
```

## Results

| Dataset | Model | Accuracy | Macro F1 | Test rows |
| --- | --- | --- | --- | --- |
| TweetEval sentiment (3 classes) | Original | 0.72 | 0.71 | 11980 |
| TweetEval sentiment (3 classes) | Augmented | 0.79 | 0.79 | 8189 |
| GoEmotions (single-label subset) | Original | 0.58 | 0.51 | 10712 |
| GoEmotions (single-label subset) | Augmented | 0.83 | 0.83 | 23000 |
| DAIR Emotion (6 classes) | Original | 0.93 | 0.90 | 4000 |
| DAIR Emotion (6 classes) | Augmented | 0.97 | 0.97 | 8114 |

### How to read these results

The augmented data was split 80/20 after the synthetic text had been added. The augmented model was therefore tested on a set that contains synthetic examples and is class balanced, while the original model was tested on real data only. The two scores are not a like-for-like comparison, and the gains cannot be attributed to augmentation alone. The next step is to score both models on the same held-out set of real examples.

## Repository structure

```
.
├── tweeteval/
│   ├── tweetevalfinal2.ipynb
│   ├── augmented_tweeteval_sentiment.csv
│   ├── smollm/
│   ├── roberta_classifierog/
│   └── roberta_classifieraugmented/
├── goemotion/
│   ├── goemotionsfinal2.ipynb
│   ├── augmented_go_emotions.csv
│   ├── smollm/
│   ├── roberta_classifierog/
│   └── roberta_classifieraugmented/
├── dairemotion/
│   ├── dairemotionfinal2.ipynb
│   ├── augmented_dair_emotion.csv
│   ├── smollm/
│   ├── roberta_classifierog/
│   └── roberta_classifieraugmented/
├── research_paper.pdf
└── PID-130_research_paper_springer.pdf
```

Each dataset folder holds one notebook, the augmented CSV, the fine-tuned SmolLM checkpoints and the two RoBERTa classifiers (original and augmented). The notebooks, model weights and CSV files are stored with Git LFS.

## Running it

```
git lfs install
git clone https://github.com/Adrian-patrick/project-conditional-text-generation-and-augmentation-for-sentiment-classification.git
cd project-conditional-text-generation-and-augmentation-for-sentiment-classification
git lfs pull
```

Then open the notebook for the dataset you want to run (`tweetevalfinal2.ipynb`, `goemotionsfinal2.ipynb` or `dairemotionfinal2.ipynb`).

Some cells contain hard-coded local Windows paths for loading and saving files and models. Change these to match your own directory layout before running the notebook.

Fine-tuning the generation model and the classifiers needs a GPU in practice.

## Papers

- [research_paper.pdf](research_paper.pdf)
- [PID-130_research_paper_springer.pdf](PID-130_research_paper_springer.pdf)

## Next steps

- Score the original and augmented classifiers on the same held-out set of real examples.
- Re-split the data before augmentation, so both models are evaluated on real test data.
- Re-run the comparison to see how much of the reported gain comes from augmentation.
