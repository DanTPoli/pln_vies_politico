# PLN — Estimativa de Viés Político

Pipeline de coleta, limpeza, treinamento e avaliação de modelos de NLP para estimativa de viés político em textos jornalísticos.

## Estrutura
- `configuracoes/`: parâmetros de treino e mapeamento de portais
- `dados/`: camadas de dados (`01_brutos` até `04_avaliacao_manual`)
- `codigo/`: código modular do pipeline
- `modelos/`: checkpoints salvos localmente
- `relatorios/`: métricas e análises de erro
- `exploracao/`: notebooks de análise exploratória

## Comandos rápidos
Ativar ambiente virtual manualmente no PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar dependências:
```powershell
pip install -r dependencias.txt
```