# Classificação de Intenções em Português com LLMs

Benchmark reproduzível comparando prompts **zero-shot** e **few-shot** na classificação de comandos de alarmes e calendário do dataset **Amazon MASSIVE** em português, usando **Qwen2.5 3B** via Ollama e apenas a biblioteca padrão do Python.

## Principais resultados (execução de referência)

Adicionar 1 demonstração rotulada por classe (few-shot) elevou o Macro-F1 do **Qwen2.5 3B** de **66,61%** (zero-shot) para até **83,96%** no teste oficial do MASSIVE (498 exemplos por condição, totalizando 1.992 chamadas).

| Condição | Macro-F1 | Acurácia | Respostas inválidas |
| --- | ---: | ---: | ---: |
| Zero-shot | 66,61% | 68,47% | 1 |
| Few-shot 42 | 83,96% | 81,12% | 4 |
| Few-shot 43 | 72,13% | 70,68% | 1 |
| Few-shot 44 | 70,78% | 66,67% | 1 |

O teste oficial foi executado no Windows 11 com Python 3.14.3, Ollama 0.40.14 e Qwen2.5 3B em GPU (digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`). Veja a [configuração de referência](referencia/config.json) e o [arquivo de métricas](referencia/metrics.json).

## Pergunta e desenho

Quanto adicionar demonstrações rotuladas ao prompt altera o macro-F1 do mesmo modelo no teste oficial? A comparação aplica as mesmas instruções, lista de rótulos, opções de geração e entradas às duas condições. No few-shot, insere-se uma demonstração de treino por classe como pares de mensagens antes do comando avaliado. O código escolhe três conjuntos com sementes 42, 43 e 44 e alterna a ordem das condições ao longo dos itens. A semente de geração é 42 em todas as chamadas. Os pesos ficam fixos.

O recorte usa os cenários `alarm` e `calendar` da versão 1.0 do MASSIVE em português de Portugal. O código usa `utt` como entrada e `intent` como referência. Demonstrações vêm de `train`, excluindo comandos com texto idêntico em validação ou teste após remover espaços das extremidades e ignorar diferenças de caixa. Use `dev` para verificar viabilidade e ajustar as instruções. Depois congele o código, o modelo e os parâmetros antes de abrir a avaliação no teste.

| Intenção | Treino | Validação | Teste |
| --- | ---: | ---: | ---: |
| alarm_query | 130 | 19 | 34 |
| alarm_remove | 78 | 14 | 21 |
| alarm_set | 182 | 31 | 41 |
| calendar_query | 566 | 102 | 126 |
| calendar_remove | 312 | 47 | 67 |
| calendar_set | 810 | 131 | 209 |
| Total | 2.078 | 344 | 498 |

## Reprodução local

Você precisa de Git, Python 3.10 ou posterior, `curl`, `tar` e Ollama em execução. O código Python usa apenas a biblioteca padrão. O modelo proposto é Qwen2.5 3B, quantização Q4_K_M, com download de aproximadamente 1,9 GB. Use o mesmo digest de modelo para reproduzir uma execução. A duração depende do hardware.

```sh
git clone https://github.com/Paulodemczuk/llm-intent-classification-pt.git
cd llm-intent-classification-pt
curl.exe --fail --location https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz --output massive-1.0.tar.gz
tar -xf massive-1.0.tar.gz 1.0/data/pt-PT.jsonl
python -B -m unittest -v
python experimento.py 1.0/data/pt-PT.jsonl --inspect --split test
ollama pull qwen2.5:3b
```

Em Linux e macOS, use `curl` no lugar de `curl.exe` e `python3` se esse for o nome do seu executável. Se a API local estiver indisponível, abra o aplicativo Ollama ou execute `ollama serve` em outro terminal. O SHA-256 esperado do JSONL é `af89ce740b98e8fe73a0fb3ba69a296837910f037e954b87409ef41d467d3da0`.

### Piloto na validação

```sh
python experimento.py 1.0/data/pt-PT.jsonl --split dev --limit-per-class 3 --output results/piloto
```

São 18 itens e 72 chamadas. Confira o tempo, os rótulos gerados e a taxa de respostas inválidas. Como referência para a execução completa, multiplique o tempo médio por chamada por 1.992. Registre o hardware usado e a versão do Ollama. Se ajustar modelo ou prompt após o piloto, registre a configuração final e repita o piloto na validação.

### Avaliação final

```sh
python experimento.py 1.0/data/pt-PT.jsonl --split test --output results/teste
```

Esse comando avalia os 498 exemplos de teste nas quatro condições, totalizando 1.992 chamadas. Caso o orçamento exija um teste menor, fixe o limite por classe com base no piloto antes de avaliar qualquer item de teste e informe o recorte e seus suportes no artigo. Cada execução exige uma pasta nova. Em caso de interrupção, preserve o arquivo parcial para diagnóstico e reexecute com outro nome. Só use uma execução completa para calcular os resultados do artigo.

## Arquivos e interpretação

### Reproduzindo a execução de referência

O comando abaixo usa IPv4 diretamente para evitar a demora de conexão observada no piloto com `localhost`:

```sh
python -B -u -c "import experimento as e; e.SERVER='http://127.0.0.1:11434/api/'; e.main()" 1.0/data/pt-PT.jsonl --split test --output results/teste-oficial
```

Compare o hash da base, o digest do modelo, as opções de geração, os IDs avaliados e as demonstrações com a [configuração de referência](referencia/config.json) e o [arquivo de métricas](referencia/metrics.json). O teste usa 498 itens por condição. A execução em outro hardware ou versão do Ollama pode produzir diferenças mesmo com temperatura zero. Registre o ambiente e compare as métricas e as matrizes de confusão. Use os tempos da própria máquina para estimar o custo local.

### Saídas de cada execução

| Arquivo | Conteúdo |
| --- | --- |
| `config.json` | Hash do dataset, IDs na ordem avaliada, demonstrações e mensagens, digest do modelo, opções de geração, versões e plataforma. |
| `predictions.jsonl` | Uma linha por condição e item, com referência, resposta bruta, tokens e latência medida no cliente. |
| `metrics.json` | Macro-F1, acurácia, precisão, recall, F1 e suporte por classe, matriz de confusão, taxa de saídas inválidas e medidas de custo por condição. Inclui os deltas pareados de macro-F1 e a média e o desvio-padrão amostral desses deltas. |

Uma resposta é válida se, após remover espaços das extremidades, coincidir exatamente com um rótulo. Saídas inválidas entram como erro e aparecem na coluna `<invalid>` da matriz. Macro-F1 é a média aritmética do F1 das seis classes. O desvio-padrão dos deltas descreve a sensibilidade às demonstrações e sua ordem, com o mesmo teste em todas as condições. O tempo inclui a comunicação com o serviço e pode variar com cache, carregamento do modelo e hardware. Compare tokens e latência separadamente.

Para o artigo, reporte o macro-F1 do zero-shot e dos três conjuntos few-shot, examine os pares de intenções com mais confusões e compare as saídas inválidas e o custo. Limite as conclusões a este modelo, recorte e variedade linguística. O pré-treino do modelo pode ter incluído exemplos de benchmarks públicos e a filtragem do experimento cobre apenas duplicatas textuais das demonstrações.

## Fontes

- [MASSIVE, repositório e download oficiais](https://github.com/alexa/massive)
- [FitzGerald et al., artigo original do MASSIVE](https://arxiv.org/abs/2204.08582)
- [Qwen2.5 3B no Ollama](https://ollama.com/library/qwen2.5:3b)
- [API de chat do Ollama](https://docs.ollama.com/api/chat)

## Licença

O código deste repositório está licenciado sob a licença [MIT](LICENSE). O dataset **Amazon MASSIVE** não é versionado neste repositório e segue sua própria licença ([CC BY 4.0](https://github.com/alexa/massive)).
