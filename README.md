# Explorando IA Generativa com Azure

Este repositório contém anotações e insights sobre os conceitos fundamentais de Inteligência Artificial Generativa, com foco nas ferramentas Azure Speech Studio e Language Studio.

## 📚 Índice

- [Fundamentos da IA Generativa](#fundamentos-da-ia-generativa)
- [PLN vs LLMs](#pln-vs-llms)
- [Arquitetura Transformer](#arquitetura-transformer)
- [Processamento de Linguagem Natural](#processamento-de-linguagem-natural)
- [Copilotos de IA](#copilotos-de-ia)
- [Engenharia de Prompts](#engenharia-de-prompts)
- [Cargas de Trabalho comuns de IA](#cargas-de-trabalho-comuns-de-ia)
- [Mineração de Conhecimento](#mineração-de-conhecimento)
- [IA Responsável](#ia-responsável)
- [Machine Learning](#machine-learning)
- [Deep Learning e Redes Neurais](#deep-learning-e-redes-neurais)
- [Azure Machine Learning](#azure-machine-learning)
- [Análise de Texto e Linguagem](#análise-de-texto-e-linguagem)
- [Tradução](#tradução)
- [🧪 Testes Práticos com Azure](#-testes-práticos-com-azure)
  - [Azure Speech Studio](#azure-speech-studio---transcrição-de-áudio-com-ruído-de-fundo)
  - [Azure Language Studio](#azure-language-studio---análise-de-sentimento-e-opinião)

---

## Fundamentos da IA Generativa

### O que são?

Programas de Inteligência Artificial que aprenderam a ler e escrever analisando milhões de textos.

### Como funcionam?

Eles não "pensam" como nós. Eles calculam estatisticamente, palavra por palavra, qual é o termo mais provável de vir a seguir numa frase para fazer sentido.

![Processamento de Linguagem Natural](./resources/pln.png)

---

## PLN vs LLMs

PLN (Processamento de Linguagem Natural) é a **ciência**, e os LLMs são o **produto** mais avançado dela.

- **PLN:** É a área geral da Computação que estuda como fazer computadores entenderem a língua humana (falar, ler, traduzir). É o "guarda-chuva".

- **LLMs:** São uma ferramenta específica _dentro_ do PLN. São modelos gigantescos que usam as técnicas mais modernas de PLN para gerar textos complexos.

**Resumo:** Se PLN fosse a "Medicina", os LLMs seriam uma "Cirurgia Robótica Avançada". Tudo é medicina, mas um é a técnica de ponta.

---

## Arquitetura Transformer

O **Transformador** (Transformer) é a arquitetura ("planta de construção") que tornou os modelos de linguagem grandes possíveis. É o "motor" por trás do GPT e do Gemini.

### Como era antes

Os modelos antigos liam uma frase palavra por palavra, da esquerda para a direita. Se a frase fosse longa, eles "esqueciam" o começo quando chegavam no fim.

### A inovação do Transformador

Ele consegue ler a frase **inteira de uma vez só**.

### O Segredo: Mecanismo de Atenção

Ele usa um mecanismo chamado "Atenção". Ele consegue conectar palavras que estão longe uma da outra para entender o contexto.

**Exemplo:**

Na frase: _"O **banco** negou o empréstimo porque **ele** estava sem fundos."_

Um modelo antigo ficaria confuso. O Transformador "presta atenção" e conecta a palavra "**ele**" diretamente a "**banco**", entendendo perfeitamente o sentido, sem precisar ler tudo o que está no meio de forma linear.

### Codificador e Decodificador

Imagine o Transformador como uma equipe de duas pessoas trabalhando juntas para traduzir ou responder algo:

#### 1. Codificador (O Leitor/Entendedor)

- A função dele é **ler a entrada** (sua pergunta ou texto).
- Ele converte as palavras em uma "ideia matemática" (vetores), capturando todo o contexto e significado. Ele não gera texto, apenas cria um resumo abstrato do que leu.

#### 2. Decodificador (O Escritor/Gerador)

- A função dele é **produzir a saída**.
- Ele recebe a "ideia" do Codificador e começa a prever a próxima palavra, uma por uma, até formar a frase completa da resposta.

**Resumo prático:**

- O **Codificador** cria o mapa do tesouro.
- O **Decodificador** segue o mapa para escrever o texto final.

_Curiosidade:_ O **GPT** usa quase que exclusivamente a parte do **Decodificador** (por isso ele é tão bom em _gerar_ texto), enquanto modelos de busca (como o BERT do Google) usam o **Codificador** (pois precisam _entender_ o que você pesquisou).

---

## Processamento de Linguagem Natural

São os dois primeiros passos para a máquina "ler" o seu texto.

### 1. Tokenização (O Picotador)

O computador não entende frases inteiras. Ele precisa quebrar tudo em pedacinhos.

- **O que faz:** Pega o seu texto e o fatia em unidades menores chamadas **Tokens** (podem ser palavras inteiras, pedaços de palavras ou até letras).

- **Resultado:** Transforma o texto "Eu gosto de IA" em uma lista de números de identificação (IDs).
  - Exemplo: `[Eu, gosto, de, IA]` viram `[101, 450, 12, 99]`.

### 2. Embeddings (Inserções)

Apenas os números da tokenização não têm significado (o número 101 não diz se "Eu" é um verbo ou um pronome). Os embeddings resolvem isso.

![Embeddings](./resources/embedding.png)

- **O que faz:** Converte cada token em uma lista complexa de coordenadas numéricas (um vetor).

- **O segredo:** Palavras com **significados parecidos** ficam com números parecidos.

- **Resultado:** O computador entende matematicamente que "Rei" está perto de "Rainha", mas longe de "Macarrão".

### 3. Atenção (O Holofote)

É o mecanismo que permite ao modelo olhar para **todas as palavras da frase ao mesmo tempo** e decidir quais são importantes umas para as outras.

![Mecanismo de Atenção](./resources/attention.png)

- **O que faz:** Para cada palavra que o modelo lê, ele atribui um "peso" (importância) a todas as outras palavras da frase para entender o significado daquela específica.

- **Analogia:** Imagine que você está numa festa barulhenta. O mecanismo de atenção é a sua capacidade de focar apenas na voz da pessoa com quem você está conversando e ignorar o resto.

**Exemplo Prático:**

Frase: _"O **animal** não atravessou a rua porque **ele** estava cansado."_

Sem atenção, o computador não sabe quem é "**ele**".

Com a **Atenção**, o modelo cria uma conexão forte (uma linha grossa) entre "**ele**" e "**animal**", e uma conexão fraca com "rua". Assim, ele entende que quem estava cansado era o bicho, não o asfalto.

---

## Copilotos de IA

São assistentes de Inteligência Artificial que vivem **dentro** dos programas que você usa para trabalhar (como o VS Code, Word ou Excel), e não em uma janela de chat separada.

- **A função:** Eles agem como um "autocompletar superpoderoso". Eles tentam adivinhar o que você quer fazer e sugerem o trabalho pronto antes de você terminar de digitar.

- **A regra de ouro:** O nome já diz tudo. Você é o **Piloto** (quem decide para onde ir e se a manobra é segura). A IA é o **Copiloto** (quem cuida dos botões e sugere rotas, mas não decola o avião sozinha).

**Exemplo:** Você escreve o nome de uma função no código (`calcularImposto`) e o Copiloto escreve a lógica inteira para você apenas revisar.

---

## Engenharia de Prompts

É a arte de **saber pedir** para a Inteligência Artificial.

- **O conceito:** A IA é superinteligente, mas não lê mentes. A qualidade da resposta que ela te dá depende 100% da qualidade da pergunta que você faz.

- **Na prática:** É escrever instruções (prompts) claras, dando contexto e regras para guiar o modelo. É quase como "programar" a IA usando português em vez de código.

**A diferença:**

- **Sem engenharia:** "Crie uma receita." (A IA pode te dar um bolo ou uma salada).
- **Com engenharia:** "Crie uma receita de jantar vegetariano, com alto teor de proteína, que leve menos de 30 minutos para fazer." (A IA te dá exatamente o que você precisa).

---

## Cargas de Trabalho comuns de IA

### Machine Learning (Aprendizado de Máquina)

Machine Learning é um campo da Inteligência Artificial onde os computadores aprendem a realizar tarefas sem terem sido explicitamente programados para cada passo.

![Machine Learning](./resources/machineLearning.png)

- **O conceito:** Em vez de você dar as regras ("se acontecer X, faça Y"), você dá **dados** (exemplos do passado) e o computador descobre as regras sozinho.

- **A meta:** Melhorar o desempenho em uma tarefa conforme ganha mais experiência (mais dados).

**Exemplo:**

- **Programação tradicional:** Você escreve um código dizendo "se o e-mail tiver a palavra 'oferta', marque como spam".
- **Machine Learning:** Você mostra 1.000 e-mails normais e 1.000 e-mails de spam para o computador. Ele analisa tudo e "aprende" sozinho que e-mails com "oferta", muitos links e cores vermelhas geralmente são spam.

### Visão Computacional

É a área da Inteligência Artificial que ensina computadores a **"ver" e entender** o mundo visual (fotos e vídeos), imitando a visão humana.

- **O conceito:** Para um computador, uma imagem é apenas um monte de números (pixels). A Visão Computacional usa modelos para traduzir esses números em informações úteis, identificando padrões, formas e cores.

- **O que ela faz:** Ela não só captura a imagem (como uma câmera), mas processa e toma decisões baseadas nela.

**Exemplos clássicos:**

1. **Reconhecimento Facial:** Desbloquear o celular com o rosto.
2. **Detecção de Objetos:** Carros autônomos identificando pedestres e placas de trânsito.
3. **OCR (Leitura de Texto):** Copiar um texto de uma foto de um livro.

---

## Mineração de Conhecimento

Essas são as três etapas fundamentais da **Mineração de Conhecimento** (Knowledge Mining) em sistemas de busca com IA (como o Azure AI Search). É o processo de transformar dados "bagunçados" em conhecimento útil.

![Ciclo de Mineração de Conhecimento](./resources/ingest.png)

### 1. Ingerir (Ingest)

É a fase de **coleta**.

- **O que faz:** O sistema "puxa" dados brutos de várias fontes diferentes (arquivos PDF, imagens, bancos de dados, planilhas).
- **Resumo:** Trazer a informação para dentro do sistema, não importa o formato.

### 2. Enriquecer (Enrich)

É a fase de **processamento inteligente**.

- **O que faz:** Aqui a IA entra em ação. Ela aplica "habilidades cognitivas" aos dados.
  - Exemplo: Ler texto dentro de uma foto (OCR), traduzir um documento de inglês para português, ou identificar nomes de pessoas e empresas em um texto longo.
- **Resumo:** Criar novas informações (tags e metadados) que tornam o arquivo mais valioso e pesquisável.

### 3. Explorar (Explore)

É a fase de **consumo**.

- **O que faz:** Agora que os dados estão organizados e enriquecidos, o usuário pode pesquisar neles.
- **Resumo:** Usar uma barra de pesquisa, um dashboard no Power BI ou um bot para encontrar padrões e respostas precisas nesses dados.

---

## IA Responsável

São as 6 regras de ouro (definidas principalmente pela Microsoft) para garantir que a IA seja criada para ajudar as pessoas e não causar danos ou preconceitos.

- **Justiça/Imparcialidade (Fairness):** A IA deve tratar todas as pessoas de forma igual, sem discriminar por raça, gênero ou idade.

- **Confiabilidade e Segurança (Reliability & Safety):** O sistema deve funcionar bem mesmo em situações difíceis e não pode causar danos físicos ou digitais.

- **Privacidade e Segurança (Privacy & Security):** Os dados pessoais dos usuários devem ser protegidos e não podem vazar.

- **Inclusão (Inclusiveness):** A IA deve ser acessível para todos, independentemente de deficiências físicas ou limitações.

- **Transparência (Transparency):** As pessoas precisam entender _como_ a IA tomou uma decisão (não pode ser uma "caixa preta" mágica).

- **Responsabilidade (Accountability):** Os seres humanos (criadores e usuários) são os responsáveis finais pelas ações da IA. A culpa nunca é do robô.

---

## Machine Learning

### Regressão

**Regressão** é a técnica de Machine Learning usada para **prever números**.

- **O conceito:** Imagine que você tem um histórico de dados numéricos (como o histórico de preços de casas nos últimos 10 anos). A Regressão analisa esses números para encontrar um padrão e "adivinhar" qual será o próximo valor exato.

- **A pergunta chave:** Ela responde a perguntas do tipo **"Quanto?"** ou **"Quantos?"**.

**Diferença vital:**

- **Classificação:** Adivinha a _categoria_ (Ex: "É um gato ou um cachorro?").
- **Regressão:** Adivinha o _valor_ (Ex: "Quanto custa esse cachorro?").

**Exemplos:**

1. Prever o preço de um apartamento baseado no tamanho dele.
2. Estimar a temperatura exata de amanhã (ex: 28,5°C).
3. Calcular quanto de lucro uma loja terá no próximo mês.

### Classificação Binária

**Classificação Binária** é o tipo de Machine Learning que tem que escolher entre apenas **duas opções**. É o "cara ou coroa" da IA.

- **O conceito:** O modelo recebe um dado e precisa colocá-lo em uma de duas caixas. É **Sim ou Não**, **Positivo ou Negativo**, **A ou B**. Não existe meio-termo.

- **A pergunta chave:** "Isso é X ou não é?"

**Exemplos:**

1. **Filtro de Spam:** Este e-mail é lixo ou não? (Spam / Seguro).
2. **Diagnóstico Médico:** O paciente tem a doença? (Doente / Saudável).
3. **Fraude Bancária:** Essa transação é roubada? (Fraude / Legítima).

### Ciclo de Vida do Machine Learning

O ciclo de vida completo de como uma máquina aprende, dividido em duas fases principais: o **Treinamento** (aprender) e a **Inferência** (trabalhar).

#### Fase 1: Treinamento (A Aula)

É a parte onde a máquina está aprendendo as regras.

1. **Dados de Treinamento (Features e Label):**

   - É a matéria de estudo.
   - **Features ($x$):** São as "dicas" ou características. Ex: Tamanho da casa, Bairro, Nº de quartos.
   - **Label ($y$):** É a "resposta certa" ou rótulo. Ex: O preço pelo qual a casa foi vendida.
   - _O computador recebe os dois juntos para aprender a relação entre eles._

2. **Algoritmo:**

   - É o método matemático (o "estudante"). Ele analisa os dados ($x$ e $y$) e tenta encontrar uma fórmula matemática ou padrão que conecte as dicas à resposta.

3. **Modelo ($y = f(x)$):**
   - É o resultado final. Depois que o algoritmo estudou, ele cria o **Modelo**.
   - Pense no Modelo como uma "caixa mágica" que agora sabe a regra. Ele guardou a função matemática que transforma $x$ em $y$.

#### Fase 2: Inferência (A Prova / Vida Real)

Agora que o modelo já sabe a regra, vamos usá-lo.

1. **Inferência de dados (Recursos não rotulados):**

   - Você apresenta dados novos para o modelo, mas **sem a resposta** (sem o $y$).
   - Ex: Você mostra uma casa nova com tamanho e bairro ($x$), mas não diz o preço.

2. **Predição ($\hat{y}$):**
   - O Modelo usa a regra que aprendeu e "chuta" uma resposta.
   - Ex: "Baseado no que aprendi, essa casa deve custar 500 mil". Isso é a predição.

**Resumo:** Você usa exemplos passados com respostas ($x+y$) para criar um Modelo, e depois usa esse Modelo para adivinhar a resposta de novos casos que surgirem.

---

## Deep Learning e Redes Neurais

### Aprendizado Profundo (Deep Learning)

É uma categoria avançada do Machine Learning inspirada no cérebro humano.

- **O conceito:** Enquanto o Machine Learning "normal" é bom em planilhas e números, o Deep Learning é especialista em dados complexos e bagunçados, como imagens, sons e vídeos.

- **Por que "Profundo"?** Porque ele usa **várias camadas** de processamento. A informação passa por vários filtros (como uma lasanha com muitas camadas) até chegar à conclusão final.
  - _Camada 1:_ Identifica linhas.
  - _Camada 2:_ Identifica formas.
  - _Camada 3:_ Identifica um rosto.

### Redes Neurais (O motor do Deep Learning)

São estruturas matemáticas que imitam os neurônios do nosso cérebro. Elas recebem informações, processam e passam adiante.

Para entender o funcionamento, precisamos focar nessas duas letrinhas: **$x$** e **$w$**.

- **$x$ (Input / Entrada):** É o dado que chega. Pode ser o brilho de um pixel numa foto ou o valor de uma venda. É a **informação bruta**.

- **$w$ (Weight / Peso):** É a **importância** daquela informação. É o que a rede "aprende" durante o treinamento.

**Exemplo prático:**

Imagine que a Rede Neural está decidindo se você deve Ir à Praia.

- **$x_1$ (Está sol?):** Sim (1).
- **$w_1$ (Peso do sol):** Alto (0.8), porque sol é muito importante para praia.
- **$x_2$ (Tem sorvete?):** Sim (1).
- **$w_2$ (Peso do sorvete):** Baixo (0.1), porque sorvete é bom, mas não decide o passeio.

A rede multiplica a entrada pelo peso ($x \cdot w$). Se o resultado final for alto o suficiente, a rede "dispara" a decisão: **Vá à praia!**

---

## Azure Machine Learning

É a "oficina completa" da Microsoft na nuvem para criar tudo isso que falamos acima.

- **O que é:** Uma plataforma online (site) onde cientistas de dados e desenvolvedores constroem, treinam e colocam suas IAs para funcionar.

- **Para que serve:** Em vez de fazer tudo no seu computador pessoal (que pode ser lento), você usa o poder dos supercomputadores da Microsoft.

- **Recursos principais:**
  - **AutoML:** Você joga os dados e ele testa vários algoritmos sozinho para achar o melhor.
  - **Designer:** Permite criar IAs arrastando caixinhas (sem código).
  - **Notebooks:** Para quem gosta de programar em Python.

---

## Análise de Texto e Linguagem

### NER (Named Entity Recognition)

O **NER** (Named Entity Recognition) é como um **marca-texto inteligente** para o computador.

- **O conceito:** Quando você lê um texto, você sabe instantaneamente que "Brasil" é um país e "Google" é uma empresa. O NER é a técnica de IA que ensina o computador a fazer essa mesma distinção.

- **O que ele faz:** Ele varre o texto procurando "Entidades" (coisas importantes) e as etiqueta em categorias pré-definidas.

**As categorias mais comuns são:**

- **Pessoas** (Ex: "Bill Gates")
- **Locais** (Ex: "Paris", "Rua Augusta")
- **Organizações/Empresas** (Ex: "Netflix", "ONU")
- **Datas/Tempo** (Ex: "Janeiro de 2025", "às 14h")

**Exemplo Prático:**

Frase: "A Amanda comprou um ingresso para o show em São Paulo no dia 25 de Dezembro."

O NER processa e devolve:

1. **Amanda** = `[PESSOA]`
2. **São Paulo** = `[LOCAL]`
3. **25 de Dezembro** = `[DATA]`

### Detecção de Informações Sensíveis

#### 1. PII (Personally Identifiable Information)

Em português: **Informações de Identificação Pessoal**.

- **O que é:** Qualquer dado que possa ser usado para descobrir **quem você é**.
- **Exemplos:** Seu nome completo, CPF, número de telefone, endereço de e-mail, placa do carro.
- **A IA detecta para:** Evitar vazamento de dados e fraudes.

#### 2. PHI (Protected Health Information)

Em português: **Informações de Saúde Protegidas**.

- **O que é:** É um nível acima do PII. São dados médicos confidenciais ligados a uma pessoa.
- **Exemplos:** Diagnósticos de doenças, resultados de exames de sangue, histórico de vacinação, receitas médicas.
- **A IA detecta para:** Garantir que hospitais e planos de saúde possam analisar dados sem expor a intimidade dos pacientes.

#### Como funciona a detecção?

A IA (usando PNL e NER) lê o documento e **anonimiza** (esconde) esses trechos.

**Exemplo:**

- **Texto Original:** "O paciente **João Silva** (CPF **123.456.789-00**) foi diagnosticado com **Diabetes**."
- **Texto após detecção de PII/PHI:** "O paciente **[NOME]** (CPF **[REDIGIDO]**) foi diagnosticado com **[DOENÇA]**."

### Análise de Idioma, Sentimentos, Resposta a Perguntas e Fala

Essas são funcionalidades avançadas de processamento de linguagem natural que permitem:

- **Análise de Idioma:** Identificar automaticamente em qual idioma um texto está escrito.
- **Análise de Sentimentos:** Determinar se um texto expressa emoção positiva, negativa ou neutra.
- **Resposta a Perguntas:** Extrair respostas específicas de um contexto de texto.
- **Análise de Fala:** Converter fala em texto (transcrição) e vice-versa.

---

## Tradução

### 1. Tradução de Texto (O Básico)

É a tradução instantânea, frase por frase.

- **O que faz:** Você envia uma string (texto) e recebe ela em outra língua na hora.
- **Uso:** Ideal para traduzir mensagens de chat, posts de redes sociais ou botões de um aplicativo. É o "Google Tradutor" integrado no seu código.

### 2. Tradução de Documentos (O Preservador)

É a tradução de arquivos inteiros sem bagunçar o design.

- **O que faz:** Ele pega um PDF, Word ou PowerPoint, traduz o conteúdo, mas **mantém a formatação original**.
- **A Mágica:** Se o documento original tem uma foto na esquerda e um gráfico na direita, o documento traduzido vai ter exatamente a mesma estrutura, só que com o texto em outro idioma.

### 3. Tradução Personalizada (O Especialista)

É ensinar ao tradutor o **vocabulário técnico** da sua área.

- **O Problema:** Um tradutor comum traduziria "Mouse" (de computador) como "Camundongo" (animal).
- **A Solução:** Na tradução personalizada, você "treina" a IA com seus próprios manuais e glossários para ela aprender que, na sua empresa, "Mouse" continua sendo "Mouse" e "Cloud" é "Nuvem de computação", não "Nuvem de chuva".

---

---

## 🧪 Testes Práticos com Azure

### Azure Speech Studio - Transcrição de Áudio com Ruído de Fundo

#### Objetivo do Teste

Testar a capacidade do Azure Speech Studio de transcrever corretamente um áudio do jogo **Madden NFL 20**, onde os comentaristas descrevem uma jogada em meio ao barulho intenso do estádio e da transmissão. O objetivo era verificar se a IA conseguiria distinguir a fala dos comentaristas mesmo com o ruído de fundo significativo.

#### Resultados Obtidos

A transcrição foi realizada com sucesso na maior parte do conteúdo, demonstrando a robustez do serviço. No entanto, foram identificados **2 erros específicos** que ilustram os desafios enfrentados pela IA em ambientes com ruído intenso.

#### Análise dos Erros

**Erro 1: "Pass the \*\*\*\*** and he. For the Seattle touchdown."\*\*

```json
{
  "Id": "2de7bce3623542cd96bb7675bbb5c1d4",
  "RecognitionStatus": "Success",
  "DisplayText": "Pass the ****** and he.",
  "NBest": [
    {
      "Confidence": 0.1630513,
      "Lexical": "pass the tranny and he",
      "MaskedITN": "pass the ****** and he",
      "Display": "Pass the ****** and he."
    },
    {
      "Confidence": 0.08408958,
      "Lexical": "past the twenty and he",
      "Display": "past the twenty and he"
    }
  ]
}
```

Seguido por:

```json
{
  "Id": "dd55320d4acf4bfc9d37ae03d1e427dd",
  "RecognitionStatus": "Success",
  "DisplayText": "For the Seattle touchdown.",
  "NBest": [
    {
      "Confidence": 0.47404617,
      "Lexical": "for the seattle touchdown",
      "Display": "For the Seattle touchdown."
    }
  ]
}
```

**Análise:** Este é o erro mais significativo. A confiança extremamente baixa (16.31%) na primeira frase indica que o modelo estava muito incerto. A segunda opção sugere "past the twenty and he", o que faz muito mais sentido no contexto de futebol americano, onde "twenty" se refere à linha de 20 jardas. O modelo provavelmente ouviu "twenty" mas interpretou como "tranny" devido ao ruído de fundo, e o sistema de filtro de conteúdo mascarou a palavra como `******`.

A frase correta provavelmente era: **"Past the twenty and he is in for the Seattle touchdown."** O modelo separou incorretamente a frase em duas partes ("Pass the **\*\*** and he." e "For the Seattle touchdown.") e perdeu a conexão "is in", interpretando "past" como "pass" e "twenty" como uma palavra ofensiva que foi mascarada.

**Erro 2: "a good" após "Week 1"**

```json
{
  "Id": "a16bd39cec944c708a9f3db62b033448",
  "RecognitionStatus": "Success",
  "DisplayText": "DK Metcalf, 96 yards as his guys continue to pour it on. I think all teams probably like seeing that schedule for the first time, looking at Week 1, a good we're at home.",
  "NBest": [
    {
      "Confidence": 0.83161277,
      "Lexical": "DK metcalf ninety six yards as his guys continue to pour it on i think all teams probably like seeing that schedule for the first time looking at week one a good we're at home..."
    }
  ]
}
```

**Análise:** O modelo transcreveu "a good" quando a frase correta provavelmente era **"oh good"**. Este é um erro comum em transcrições de fala, onde interjeições como "oh" podem ser confundidas com artigos como "a" devido à similaridade fonética, especialmente quando pronunciadas rapidamente ou em meio a ruído de fundo. A frase completa deveria ser: "looking at Week 1, oh good we're at home."

#### Conclusões

1. **Robustez em Ambientes Ruidosos:** O Speech Studio demonstrou capacidade de transcrever a maior parte do conteúdo mesmo com ruído significativo de estádio e transmissão.

2. **Limitações Identificadas:**

   - Palavras curtas ou truncadas pelo ruído podem ser mal interpretadas
   - Termos técnicos específicos do contexto (como "twenty" referindo-se a jardas) podem ser confundidos com palavras similares foneticamente
   - A confiança baixa (< 20%) é um bom indicador de que a transcrição pode estar incorreta

3. **Recomendações:**
   - Para melhorar a precisão, considerar pré-processamento de áudio para redução de ruído
   - Utilizar modelos customizados treinados com vocabulário específico do domínio (futebol americano)
   - Implementar validação pós-processamento para frases com baixa confiança

#### Exemplo de Transcrição Bem-Sucedida

```json
{
  "Id": "a16bd39cec944c708a9f3db62b033448",
  "RecognitionStatus": "Success",
  "DisplayText": "DK Metcalf, 96 yards as his guys continue to pour it on. I think all teams probably like seeing that schedule for the first time, looking at Week 1, a good we're at home. This is why you want to be home in Week 1. They're looking sharp.",
  "NBest": [
    {
      "Confidence": 0.83161277,
      "Lexical": "DK metcalf ninety six yards as his guys continue to pour it on..."
    }
  ]
}
```

Esta transcrição teve alta confiança (83.16%) e capturou corretamente nomes próprios, números e contexto do jogo.

![Exemplo Speech Studio](./resources/exemploEstudioDeFala.png)

---

### Azure Language Studio - Análise de Sentimento e Opinião

#### Contexto do Teste

Devido a limitações na criação de recursos personalizados no Language Studio (um bloqueio comum em contas de estudante/gratuitas quando a região está sobrecarregada ou possui limitações de capacidade), foi realizada a análise de uma avaliação de produto existente disponível na plataforma.

**Nota:** Contas gratuitas ou de estudante do Azure frequentemente enfrentam restrições na criação de novos recursos, especialmente em regiões populares. Isso é uma limitação conhecida da plataforma e pode ser contornada tentando outras regiões ou aguardando disponibilidade de capacidade.

#### Texto Analisado

![Texto Pronto para Análise](./resources/ExemploLanguageStudio1.png)

```
I bought a size S and it fit perfectly. I found the zipper a little bit difficult to get up & down due to the side rushing. The color and material are beautiful in person. Amazingly comfortable!
```

#### Resultados da Análise

**Sentimento Geral do Documento:**

- **Sentimento:** Mixed (Misto)
- **Confiança:** 74.00%
- **Distribuição:**
  - Positivo: 74.00%
  - Neutro: 1.00%
  - Negativo: 25.00%

#### Análise Detalhada por Sentença

**Sentença 1: "I bought a size S and it fit perfectly."**

![Análise Sentença 1](./resources/ExemploLanguageStudio2.png)

```json
{
  "sentiment": "positive",
  "confidenceScores": {
    "positive": 0.95,
    "neutral": 0.04,
    "negative": 0.01
  },
  "text": "I bought a size S and it fit perfectly. "
}
```

- **Sentimento:** Positivo (95% de confiança)
- **Análise:** Avaliação claramente positiva sobre o tamanho e o ajuste do produto.

**Sentença 2: "I found the zipper a little bit difficult to get up & down due to the side rushing."**

```json
{
  "sentiment": "negative",
  "confidenceScores": {
    "positive": 0,
    "neutral": 0,
    "negative": 0.99
  },
  "text": "I found the zipper a little bit difficult to get up & down due to the side rushing. ",
  "targets": [
    {
      "sentiment": "negative",
      "confidenceScores": {
        "positive": 0,
        "negative": 1
      },
      "text": "zipper",
      "relations": [
        {
          "relationType": "assessment",
          "ref": "#/documents/0/sentences/1/assessments/0"
        }
      ]
    }
  ],
  "assessments": [
    {
      "sentiment": "negative",
      "confidenceScores": {
        "positive": 0,
        "negative": 1
      },
      "text": "difficult",
      "isNegated": false
    }
  ]
}
```

- **Sentimento:** Negativo (99% de confiança)
- **Opinião Extraída:**
  - **Target (Aspecto):** "zipper"
  - **Assessment (Avaliação):** "difficult" (negativo, 100%)
- **Análise:** O modelo identificou corretamente que a reclamação é especificamente sobre o zíper, não sobre o produto em geral.

**Sentença 3: "The color and material are beautiful in person."**

![Análise Sentença 2 e 3](./resources/ExemploLanguageStudio3.png)

```json
{
  "sentiment": "positive",
  "confidenceScores": {
    "positive": 0.99,
    "neutral": 0,
    "negative": 0
  },
  "text": "The color and material are beautiful in person. ",
  "targets": [
    {
      "sentiment": "positive",
      "text": "color",
      "relations": [
        {
          "relationType": "assessment",
          "ref": "#/documents/0/sentences/2/assessments/0"
        }
      ]
    },
    {
      "sentiment": "positive",
      "text": "material",
      "relations": [
        {
          "relationType": "assessment",
          "ref": "#/documents/0/sentences/2/assessments/0"
        }
      ]
    }
  ],
  "assessments": [
    {
      "sentiment": "positive",
      "confidenceScores": {
        "positive": 1,
        "negative": 0
      },
      "text": "beautiful",
      "isNegated": false
    }
  ]
}
```

- **Sentimento:** Positivo (99% de confiança)
- **Opinião Extraída:**
  - **Targets (Aspectos):** "color" e "material"
  - **Assessment (Avaliação):** "beautiful" (positivo, 100%)
- **Análise:** O modelo identificou que ambos os aspectos (cor e material) recebem a mesma avaliação positiva.

**Sentença 4: "Amazingly comfortable!"**

```json
{
  "sentiment": "positive",
  "confidenceScores": {
    "positive": 0.99,
    "neutral": 0,
    "negative": 0
  },
  "text": "Amazingly comfortable!"
}
```

- **Sentimento:** Positivo (99% de confiança)
- **Análise:** Avaliação extremamente positiva sobre o conforto do produto.

![Análise Sentença 4 e Texto Original](./resources/ExemploLanguageStudio4.png)

#### Insights Obtidos

1. **Análise de Sentimento:** O Language Studio consegue identificar sentimentos diferentes em cada sentença, permitindo uma análise mais precisa do que uma avaliação geral.

2. **Opinion Mining (Mineração de Opinião):** A funcionalidade de extração de opiniões identificou corretamente:

   - Os aspectos específicos mencionados (zipper, color, material)
   - As avaliações associadas a cada aspecto (difficult, beautiful)
   - A relação entre aspectos e avaliações

3. **Precisão Alta:** Todas as análises apresentaram confiança acima de 95%, demonstrando alta precisão do modelo.

4. **Limitações Enfrentadas:** A impossibilidade de criar um recurso personalizado para testar com texto próprio é uma limitação real de contas gratuitas/estudante, mas os exemplos disponíveis permitiram uma compreensão completa das capacidades do serviço.

5. **Teste Desejado (Não Realizado):** Um teste interessante que seria realizado se fosse possível criar um recurso personalizado, seria verificar a capacidade da IA de distinguir sentimentos em textos complexos e potencialmente confusos. A ideia seria criar um texto que misturasse opiniões positivas sobre outros produtos com opiniões negativas sobre o produto em questão, para testar se o modelo conseguiria identificar corretamente os diferentes aspectos e seus sentimentos associados, mesmo quando há informações conflitantes no mesmo texto. Este tipo de teste seria valioso para avaliar a robustez do sistema em cenários mais desafiadores do mundo real.

#### Estrutura Completa do JSON de Resposta

```json
{
  "documents": [
    {
      "id": "id__1497",
      "sentiment": "mixed",
      "confidenceScores": {
        "positive": 0.74,
        "neutral": 0.01,
        "negative": 0.25
      },
      "sentences": [
        {
          "sentiment": "positive",
          "confidenceScores": {
            "positive": 0.95,
            "neutral": 0.04,
            "negative": 0.01
          },
          "text": "I bought a size S and it fit perfectly. "
        }
        // ... outras sentenças
      ]
    }
  ],
  "errors": []
}
```

#### Conclusões

O Azure Language Studio demonstrou excelente capacidade em:

- Identificar sentimentos em nível de documento e sentença
- Extrair opiniões específicas sobre aspectos do produto
- Relacionar aspectos (targets) com suas avaliações (assessments)
- Fornecer scores de confiança altos e precisos

Apesar das limitações de conta gratuita/estudante, a análise dos exemplos disponíveis forneceu insights valiosos sobre as capacidades de análise de sentimento e mineração de opiniões da plataforma.

---

## 📚 Recursos Úteis

- [Explore Speech Studio - Laboratório no Microsoft Learning](https://learn.microsoft.com/)
- [Analyze text with Language Studio - Laboratório no Microsoft Learning](https://learn.microsoft.com/)
- [GitHub Quick Start](https://github.com/)
- [Documentação do GitHub](https://docs.github.com/)
- [GitHub Markdown Guide](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax)

---

**Desafio de Projeto - DIO | Avanade .NET**
