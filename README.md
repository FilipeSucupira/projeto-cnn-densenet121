# Transfer Learning e Fine-Tuning em CNNs — DenseNet-121 (`pc_parts`)

Classificação de imagens de componentes e periféricos de computadores em **14 classes** utilizando **DenseNet-121** (`DenseNet121_Weights.IMAGENET1K_V1`) em PyTorch.

## Estrutura do Projeto
- `notebooks/01_pipeline_cnn_transfer_learning.ipynb` — notebook principal (Etapas 1, 2, 3, análise visual preliminar e planejamento de Fine-Tuning A e B).
- `src/` — módulos auxiliares (`dedup.py`, `data.py`, `models.py`, `metrics.py`, `gradcam.py`).
- `docs/densenet121_architecture.png` — diagrama técnico da DenseNet-121 adaptada para 14 classes.
- `data/splits/` — manifestos CSV estratificados e portáveis (`train.csv`, `val.csv`, `test.csv`, `class_to_idx.csv`).
- `Material/pc_parts/` — dataset de imagens (14 classes).
- `models/` — checkpoints `.pth` gerados durante o treinamento.

## Execução no Google Colab (GPU T4 Gratuita)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FilipeSucupira/projeto-cnn-densenet121/blob/main/notebooks/01_pipeline_cnn_transfer_learning.ipynb)

1. Clique no botão **Open in Colab** acima (ou abra no Colab via **Arquivo → Abrir notebook → GitHub**).
2. Ative a GPU gratuita: **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**.
3. Clique em **Ambiente de execução → Executar tudo** (`REPO_URL` já está preenchida na primeira célula).
4. Ao final, ative `SAVE_TO_DRIVE = True` (ou `DOWNLOAD_LOCAL = True`) na última célula para guardar `models/densenet121_frozen_baseline.pth` e salve o notebook com as saídas (**Arquivo → Salvar uma cópia no GitHub**).
