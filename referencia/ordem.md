# Análise exploratória da ordem das demonstrações

O conjunto 42 foi escolhido após o teste principal por ter obtido o maior macro-F1. A análise mantém os seus seis exemplos e move os primeiros 1, 2 ou 3 pares para o fim. Usa os mesmos 498 IDs, modelo, prompt de sistema e opções de geração. Os resultados descrevem as ordens testadas para esse conjunto.

Depois de seguir a preparação no README, rode o trecho abaixo com o Python do ambiente do experimento. Salve-o na raiz do clone ou execute em uma célula com o diretório atual na raiz. O campo zero em cada execução é um controle repetido. Em results/ordem, few_1, few_2 e few_3 designam o número de pares deslocados.

~~~python
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import experimento as e

raw = Path("1.0/data/pt-PT.jsonl").read_bytes()
ref = json.loads(Path("referencia/config.json").read_text(encoding="utf-8"))
rows = [json.loads(line) for line in raw.splitlines()]
labels, targets, demos = e.prepare(rows, "test", 0, [42])
original = demos[42]
assert sha256(raw).hexdigest() == ref["dataset_sha256"]
assert original == ref["demonstrations"]["few_42"]
assert [row["id"] for row in targets] == ref["target_ids"]
assert e.OPTIONS == ref["options"]

e.SERVER = "http://127.0.0.1:11434/api/"
model = ref["model"]["name"]
assert any(item["name"] == model and item["digest"] == ref["model"]["digest"]
           for item in e.api("tags")["models"])

rotations = {k: original[k:] + original[:k] for k in (1, 2, 3)}
for folder, groups in (("ordem", rotations), ("ordem-controle", demos)):
    args = SimpleNamespace(model=model, output=Path("results") / folder,
                           split="test", limit_per_class=0)
    e.run(args, raw, labels, targets, groups)
~~~

| Ordem | Macro-F1 | Acurácia | Criação de evento prevista como definição de alarme |
| --- | ---: | ---: | ---: |
| Original, teste principal | 83,96% | 81,12% | 32 |
| Rotação 1 | 78,22% | 76,10% | 62 |
| Rotação 2 | 80,47% | 77,31% | 59 |
| Rotação 3 | 72,37% | 70,48% | 66 |

Na repetição da ordem original, o macro-F1 foi 85,04% e a acurácia foi 82,33%. Oito respostas mudaram em relação ao teste principal após remover espaços nas extremidades. O zero-shot repetido na rodada das rotações mudou três respostas em relação ao teste principal.
