# PLN — Estimativa de Viés Político

Pipeline de coleta, limpeza, treinamento e avaliação de modelos de NLP para estimativa de viés político em textos jornalísticos.

## Estrutura
- `configs/`: parâmetros de treino e mapeamento de portais
- `data/`: camadas de dados (`01_raw` até `04_gold_eval`)
- `src/`: código modular do pipeline
- `models/`: checkpoints salvos localmente
- `reports/`: métricas e análises de erro