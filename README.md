# Transfer Learning e Fine-Tuning em CNNs — DenseNet-121 (`pc_parts`)

Classificação de imagens de componentes e periféricos de computadores em **14 classes** utilizando **DenseNet-121** (`DenseNet121_Weights.IMAGENET1K_V1`) em PyTorch.

**Equipe:** Everton Gustavo • Filipe César • Kayury Carneiro  
**Dataset:** [Kaggle — PC Parts Images Dataset (Classification)](https://www.kaggle.com/datasets/asaniczka/pc-parts-images-dataset-classification)

## Estrutura do Projeto
- `notebooks/01_pipeline_cnn_transfer_learning.ipynb` — pipeline completo (Etapas 1 a 7 da lauda: DenseNet-121, saneamento MD5, EDA, Base Congelada, Fine-Tuning A e B, comparação nas 3 condições, matrizes em `%`, rastreamento das mesmas imagens, Grad-CAM, recomendação, teste isolado e imagem externa).
- `notebooks/02_inferencia_modelo_salvo.ipynb` — notebook independente da Etapa 7 (carrega `models/densenet121_modelo_recomendado.pth` sem repetir treino e faz previsão + Grad-CAM em imagem externa).
- `src/` — módulos auxiliares (`dedup.py`, `data.py`, `models.py`, `metrics.py`, `gradcam.py`).
- `docs/densenet121_architecture.png` — diagrama geral da DenseNet-121 adaptada para 14 classes.
- `docs/densenet121_finetuning_strategies.png` — diagrama comparativo congelado vs. descongelado (Base Congelada, Fine-Tuning A e Fine-Tuning B).
- `data/splits/` — manifestos CSV estratificados e portáveis (`train.csv`, `val.csv`, `test.csv`, `class_to_idx.csv`).
- `Material/pc_parts/` — dataset de imagens (14 classes).
- `models/` — checkpoints `.pth` salvos durante o treinamento.

## Execução no Google Colab (GPU T4 Gratuita — ~10 min no total)
[![Open In Colab — Pipeline Completo](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FilipeSucupira/projeto-cnn-densenet121/blob/main/notebooks/01_pipeline_cnn_transfer_learning.ipynb)

1. Clique no botão **Open in Colab** acima.
2. Ative a GPU gratuita: **Tempo de execução → Alterar o tipo de tempo de execução → T4 GPU → Guardar**.
3. Clique em **Executar tudo** (executa Etapas 1 a 7 em ordem e faz backup automático dos `.pth` e CSVs no Google Drive).
4. Ao finalizar, clique em **Ficheiro → Guardar** (`Ctrl+S`) para salvar o notebook executado com todas as saídas no GitHub.
