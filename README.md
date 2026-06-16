# Chatinho - Chatbot de Tarefas com Keras, NLTK e Busca Semantica

Projeto academico de um chatbot em Python para gerenciamento de tarefas pelo terminal.
O sistema identifica a intencao do usuario com uma rede neural treinada em Keras/TensorFlow
e tambem usa embeddings para buscar tarefas por significado, nao apenas por palavras exatas.

## Indice

- [Visao geral](#visao-geral)
- [Funcionalidades](#funcionalidades)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Como funciona](#como-funciona)
- [Instalacao](#instalacao)
- [Como usar](#como-usar)
- [Como adicionar novas intencoes](#como-adicionar-novas-intencoes)
- [Formato das tarefas](#formato-das-tarefas)
- [Detalhes tecnicos](#detalhes-tecnicos)
- [Pontos de atencao](#pontos-de-atencao)

## Visao geral

O Chatinho e um assistente simples de tarefas. O usuario conversa com ele pelo terminal,
e o bot interpreta mensagens como:

```text
adicionar tarefa estudar python
listar tarefas
concluir tarefa
remover tarefa
tarefas relacionadas a IA
```

O projeto funciona em duas partes principais:

- **Classificacao de intencoes:** identifica o que o usuario quer fazer.
- **Busca semantica:** encontra tarefas relacionadas ao significado da frase digitada.

Com isso, o chatbot consegue responder mensagens comuns, gerenciar tarefas e encontrar
tarefas parecidas com uma busca em linguagem natural.

## Funcionalidades

- Responder saudacoes, agradecimentos e perguntas sobre o proprio bot.
- Criar tarefas.
- Listar tarefas cadastradas.
- Marcar tarefas como concluidas.
- Deletar tarefas.
- Buscar tarefas semelhantes por tema.
- Guardar um contexto simples da conversa, como historico recente e ultimas tarefas.
- Resolver referencias simples como "primeira", "segunda", "terceira" e "ultima".

## Estrutura do projeto

```text
chatbot/
|-- chatbot.py          # Arquivo principal: inicia o bot e processa mensagens
|-- treinar.py          # Treina o modelo de classificacao de intencoes
|-- intencoes.json      # Frases de exemplo, tags de intencao e respostas
|-- tarefas.json        # Base local das tarefas cadastradas
|-- tasks.py            # Funcoes auxiliares para carregar e salvar tarefas
|-- context.py          # Dicionario de contexto da conversa
|-- embeddings.py       # Gera embeddings com Sentence Transformers
|-- semantic_search.py  # Busca tarefas semelhantes usando similaridade de cosseno
|-- modelo.keras        # Modelo treinado salvo
|-- palavras.pkl        # Vocabulario gerado no treinamento
|-- classes.pkl         # Classes/intencoes geradas no treinamento
`-- requirements.txt    # Dependencias do projeto
```

Os arquivos `modelo.keras`, `palavras.pkl` e `classes.pkl` sao gerados pelo treinamento.
O arquivo `tarefas.json` funciona como uma base de dados local simples.

## Como funciona

### 1. Cadastro das intencoes

As intencoes ficam em `chatbot/intencoes.json`. Cada intencao possui:

- `tag`: nome da intencao, como `criar_tarefa` ou `listar_tarefas`.
- `padroes`: exemplos de frases que o usuario pode digitar.
- `respostas`: respostas possiveis do bot, quando a intencao e apenas conversacional.

Exemplos de intencoes existentes:

- `saudacao`
- `despedidas`
- `agradecimentos`
- `apresentacao`
- `capacidades`
- `criar_tarefa`
- `listar_tarefas`
- `concluir_tarefa`
- `deletar_tarefa`
- `buscar_tarefas_semelhantes`

### 2. Treinamento do modelo

O arquivo `treinar.py` le o `intencoes.json`, processa as frases e treina uma rede neural.

O pre-processamento segue este fluxo:

1. Converte o texto para minusculo.
2. Divide a frase em tokens com NLTK.
3. Aplica stemming com `RSLPStemmer`, adequado para portugues.
4. Cria uma representacao Bag of Words.
5. Cria o vetor de saida com a intencao correta.

A rede neural usada e uma MLP simples:

| Camada | Configuracao |
|---|---|
| Entrada | `Dense(64, activation="relu")` |
| Regularizacao | `Dropout(0.5)` |
| Oculta | `Dense(32, activation="relu")` |
| Regularizacao | `Dropout(0.5)` |
| Saida | `Dense(len(classes), activation="softmax")` |

O modelo usa `adam` como otimizador e `categorical_crossentropy` como funcao de perda.
Ao final, sao salvos:

- `modelo.keras`
- `palavras.pkl`
- `classes.pkl`

### 3. Execucao do chatbot

O arquivo `chatbot.py` carrega o modelo treinado, o vocabulario e as classes.
Depois inicia um loop no terminal:

1. O usuario digita uma mensagem.
2. O bot aplica o mesmo pre-processamento usado no treinamento.
3. O modelo calcula a probabilidade de cada intencao.
4. A intencao com maior probabilidade e selecionada.
5. Se a confianca for menor que `0.7`, o bot pede para o usuario explicar novamente.
6. Se a intencao for reconhecida, o bot executa a funcao correspondente.

As intencoes de tarefa sao ligadas a funcoes pelo dicionario `TASK_HANDLERS`:

```python
TASK_HANDLERS = {
    "criar_tarefa": cmd_criar_tarefa,
    "listar_tarefas": lambda _: cmd_listar_tarefas(),
    "concluir_tarefa": lambda _: cmd_concluir_tarefa(),
    "deletar_tarefa": lambda _: cmd_deletar_tarefa(),
    "buscar_tarefas_semelhantes": cmd_busca_semantica,
}
```

### 4. Busca semantica

A busca semantica usa o modelo:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Quando uma tarefa e criada, o nome da tarefa vira um vetor numerico, chamado embedding.
Esse vetor e salvo junto com a tarefa em `tarefas.json`.

Quando o usuario pede algo como:

```text
tarefas relacionadas a python
```

o sistema tambem transforma essa frase em embedding e compara com os embeddings das tarefas
salvas. A comparacao e feita com similaridade de cosseno, usando `scikit-learn`.

A funcao `buscar_tarefas_semelhantes` retorna ate 3 resultados com similaridade maior ou
igual a `0.55`.

## Instalacao

Entre na pasta do chatbot:

```bash
cd chatbot
```

Crie e ative um ambiente virtual:

```bash
python -m venv .venv
```

No Windows:

```bash
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

Instale as dependencias:

```bash
pip install -r requirements.txt
```

Na primeira execucao, algumas bibliotecas podem baixar recursos adicionais, como dados do NLTK
e o modelo do Sentence Transformers.

## Como usar

Para treinar ou atualizar o modelo:

```bash
python treinar.py
```

Para iniciar o chatbot:

```bash
python chatbot.py
```

Para encerrar a conversa:

```text
sair
```

Exemplos de uso:

```text
Voce: oi
Voce: adicionar tarefa estudar IA
Voce: listar tarefas
Voce: concluir tarefa
Voce: buscar tarefas de programacao
Voce: remover tarefa
```

## Como adicionar novas intencoes

1. Abra `chatbot/intencoes.json`.
2. Adicione uma nova intencao com `tag`, `padroes` e, se necessario, `respostas`.
3. Inclua varias formas diferentes de o usuario pedir a mesma coisa.
4. Execute `python treinar.py` novamente.
5. Execute `python chatbot.py`.

Se a nova intencao precisar executar uma acao, tambem sera necessario criar uma funcao em
`chatbot.py` e registra-la no dicionario `TASK_HANDLERS`.

## Formato das tarefas

As tarefas sao salvas em `tarefas.json` com este formato:

```json
{
  "nome": "estudar python",
  "feita": false,
  "embedding": [0.046, 0.160, -0.243]
}
```

Campos:

- `nome`: descricao da tarefa.
- `feita`: indica se a tarefa foi concluida.
- `embedding`: vetor usado para busca semantica.

## Detalhes tecnicos

| Item | Detalhe |
|---|---|
| Linguagem | Python |
| Interface | Terminal |
| Modelo de intencao | Rede neural Keras/TensorFlow |
| Pre-processamento | NLTK com tokenizacao e `RSLPStemmer` |
| Representacao para intencoes | Bag of Words |
| Busca semantica | Sentence Transformers |
| Comparacao semantica | Similaridade de cosseno |
| Persistencia | JSON e Pickle |
| Arquivo de tarefas | `tarefas.json` |
| Threshold de intencao | `0.7` |
| Threshold semantico | `0.55` |

Principais dependencias usadas:

- `tensorflow`
- `keras`
- `nltk`
- `numpy`
- `sentence-transformers`
- `scikit-learn`
- `torch`
- `transformers`

## Pontos de atencao

- O chatbot deve ser executado a partir da pasta `chatbot/`, pois os caminhos dos arquivos sao relativos.
- O arquivo `tarefas.json` pode ficar grande porque salva os embeddings completos de cada tarefa.
- Algumas funcoes de carregar e salvar tarefas aparecem tanto em `tasks.py` quanto em `chatbot.py`.
- O `requirements.txt` contem algumas bibliotecas que nao sao usadas diretamente no fluxo principal atual.
- Ao mudar `intencoes.json`, e necessario treinar novamente para atualizar `modelo.keras`, `palavras.pkl` e `classes.pkl`.
