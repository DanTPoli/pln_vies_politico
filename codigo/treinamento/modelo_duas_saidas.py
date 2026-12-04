import torch
import torch.nn as nn
from transformers import AutoModel


class ModeloViesDuasSaidas(nn.Module):
    def __init__(self, nome_modelo_base: str, taxa_dropout: float = 0.2) -> None:
        super().__init__()
        self.codificador = AutoModel.from_pretrained(nome_modelo_base)
        dim_oculta = self.codificador.config.hidden_size

        self.dropout = nn.Dropout(taxa_dropout)
        self.cabeca_direcao = nn.Linear(dim_oculta, 1)
        self.cabeca_intensidade = nn.Linear(dim_oculta, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        saidas = self.codificador(input_ids=input_ids, attention_mask=attention_mask)
        estados_ocultos = saidas.last_hidden_state

        # Mean pooling ponderado pela mascara de atencao (ignora tokens de padding)
        mascara = attention_mask.unsqueeze(-1).expand(estados_ocultos.size()).float()
        soma_vetores = torch.sum(estados_ocultos * mascara, dim=1)
        soma_mascara = torch.clamp(mascara.sum(dim=1), min=1e-9)
        representacao = self.dropout(soma_vetores / soma_mascara)

        direcao = torch.tanh(self.cabeca_direcao(representacao)).squeeze(-1)
        intensidade = torch.sigmoid(self.cabeca_intensidade(representacao)).squeeze(-1)
        return direcao, intensidade