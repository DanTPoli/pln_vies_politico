import os

os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn as nn
from transformers import AutoModel


class ModeloViesDuasSaidas(nn.Module):
    def __init__(
        self,
        nome_modelo_base: str,
        taxa_dropout: float = 0.2,
        multi_sample_dropout: bool = True,
    ) -> None:
        super().__init__()
        self.codificador = AutoModel.from_pretrained(
            nome_modelo_base,
            use_kernels=False,
        )
        dim_oculta = self.codificador.config.hidden_size

        self.usar_multi_sample_dropout = multi_sample_dropout
        self.dropout = nn.Dropout(taxa_dropout)
        self.dropouts_multiplos = nn.ModuleList(
            [nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)]
        )
        self.cabeca_direcao = nn.Linear(dim_oculta, 1)
        self.cabeca_intensidade = nn.Linear(dim_oculta, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        saidas = self.codificador(input_ids=input_ids, attention_mask=attention_mask)
        estados_ocultos = saidas.last_hidden_state

        # Mean pooling ponderado pela mascara de atencao (ignora padding)
        mascara = attention_mask.unsqueeze(-1).expand(estados_ocultos.size()).float()
        soma_vetores = torch.sum(estados_ocultos * mascara, dim=1)
        soma_mascara = torch.clamp(mascara.sum(dim=1), min=1e-9)
        representacao_base = soma_vetores / soma_mascara

        if self.training and self.usar_multi_sample_dropout:
            logits_dir = torch.stack(
                [self.cabeca_direcao(d(representacao_base)) for d in self.dropouts_multiplos],
                dim=0,
            ).mean(dim=0)
            logits_int = torch.stack(
                [self.cabeca_intensidade(d(representacao_base)) for d in self.dropouts_multiplos],
                dim=0,
            ).mean(dim=0)
        else:
            representacao = self.dropout(representacao_base)
            logits_dir = self.cabeca_direcao(representacao)
            logits_int = self.cabeca_intensidade(representacao)

        direcao = torch.tanh(logits_dir).squeeze(-1)
        intensidade = torch.sigmoid(logits_int).squeeze(-1)
        return direcao, intensidade