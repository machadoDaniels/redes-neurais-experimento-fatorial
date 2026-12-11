# 64 jeitos de treinar a mesma rede

Trabalho final de Introdução a Redes Neurais: um experimento fatorial sobre decisões de treinamento, em um problema de regressão.

Uma MLP pequena é treinada para prever o preço mediano de casas na Califórnia (California Housing, 20.640 regiões, 8 atributos). O treino é repetido com as 64 combinações de seis decisões, cada uma com duas opções, e três sementes por combinação: 192 treinos.

| Decisão | Opção A | Opção B |
|---|---|---|
| Inicialização | Kaiming uniforme | ortogonal |
| Learning rate | 0,001 | 0,01 |
| Escalonamento | nenhum | reduzir no platô |
| Momentum | 0 | 0,9 |
| Otimizador | RMSProp | Adam |
| Regularização | nenhuma | weight decay 0,001 |

Testar todas as combinações permite medir o efeito de cada decisão em 32 contextos diferentes e ver quais decisões dependem umas das outras.

Além do weight decay, mais dois tipos de regularização são avaliados à parte: parada antecipada (seção 9) e dropout com $p$ = 0,1 e 0,2 (seção 10, 12 treinos a partir da melhor configuração).

Abrir no Colab: https://colab.research.google.com/github/machadoDaniels/redes-neurais-experimento-fatorial/blob/main/experimento_fatorial_daniel.ipynb

Roteiro do vídeo: [roteiro.md](roteiro.md)

## Principais resultados

- 62 das 64 configurações ganham da regressão linear.
- Melhor configuração: inicialização ortogonal, Adam, learning rate 0,01, escalonador de platô, sem weight decay. No teste, RMSE de 51,9 mil dólares e R² de 0,79. A regressão linear faz 70,6 mil e 0,62.
- O escalonador é o ganho mais confiável: melhora o resultado em 30 dos 32 contextos.
- A pior escolha não é uma decisão isolada, é uma combinação: RMSProp com momentum 0,9 e learning rate 0,01 ocupa as 7 últimas posições, com redes que colapsam e passam a prever uma constante.
- Em três das seis decisões, a média e a mediana do efeito têm sinais opostos. O efeito médio sozinho levaria a conclusões erradas.
- Weight decay e dropout reduzem a diferença entre treino e validação, mas pioram o erro de validação (53,0 e 53,8 mil, contra 51,5 sem regularização). A rede é pequena e quase não sobreajusta.

![Efeito de cada decisão](figures/main_effects.png)

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook experimento_fatorial_daniel.ipynb
```

Depois, executar todas as células. Não precisa de GPU: os 204 treinos (192 do fatorial e 12 do dropout) levam de 4 a 6 minutos em CPU. Os dados (menos de 1 MB) são baixados na primeira execução. Para uma execução de teste em menos de um minuto, mudar `FAST = False` para `FAST = True` na primeira célula de código.

O notebook já está salvo com todas as saídas, então dá para ler tudo direto no GitHub.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `experimento_fatorial_daniel.ipynb` | Explicações, código, tabelas, gráficos e conclusões |
| `results/runs.csv` | Os 192 treinos, um por linha |
| `results/grid.csv` | As 64 configurações, com a média das sementes |
| `results/main_effects.csv` | Efeito principal de cada decisão |
| `results/interactions.csv` | Interação entre cada par de decisões |
| `results/regularization.csv` | Comparação entre nenhuma regularização, weight decay e dropout |
| `results/test.csv` | Métricas no conjunto de teste |
| `figures/` | Os gráficos do notebook |

## Estrutura do notebook

1. Preparação
2. Os dados
3. Duas referências antes da rede (chutar a média e regressão linear)
4. A rede e o treino
5. As seis decisões
6. Rodando as 64 configurações
7. Efeito principal de cada decisão
8. Interações
9. Parada antecipada
10. Um segundo tipo de regularização: dropout
11. A melhor configuração no conjunto de teste
12. Conclusões
