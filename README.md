# MedMonitor - Monitoramento Multimodal de Pacientes

Projeto do **Tech Challenge - Fase 4** (FIAP Pós Tech, IA para Devs - AI Text & Media). O objetivo é monitorar
continuamente pacientes por meio de dados multimodais (texto, áudio e vídeo) para identificar sinais precoces de risco
e alertar a equipe médica.

O desafio é dividido em três entregas técnicas:

A numeração segue a ordem do enunciado do desafio:

| Etapa | Escopo | Status |
|---|---|---|
| **1. Análise de Vídeo** | Postura e eventos fora do padrão em vídeos clínicos (MediaPipe como alternativa leve ao OpenPose, e YOLOv8) | **Concluída** |
| **2. Análise de Áudio** | Acústica local, transcrição, termos críticos e sentimento com provedores intercambiáveis | **Concluída** |
| **3. Detecção de Anomalias** | Sinais vitais, evolução de prescrições e movimentação do paciente, com alertas automáticos | **Concluída** |

> **Nota:** as Etapas 1 e 3 rodam localmente sem chaves. A Etapa 2 também tem modo local (`--no-cloud`);
> AWS e Azure são opcionais e só são usados quando configurados.

## Sumário

- [Etapa 1 - Análise de Vídeo](#etapa-1---análise-de-vídeo-concluída)
- [Etapa 2 - Análise de Áudio](#etapa-2---análise-de-áudio-concluída)
- [Etapa 3 - Detecção de Anomalias](#etapa-3---detecção-de-anomalias-concluída)
- [Dataset](#dataset)
- [Pilha de tecnologia](#pilha-de-tecnologia)
- [Arquitetura](#arquitetura)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Começando](#começando)
- [Como funcionam os detectores](#como-funcionam-os-detectores)
- [Resultados](#resultados)
- [Saídas geradas](#saídas-geradas)
- [Limitações conhecidas](#limitações-conhecidas)
- [Testes](#testes)
- [Contribuição](#contribuição)

## Etapa 1 - Análise de Vídeo (concluída)

Analisa um vídeo de fisioterapia (exercícios de joelho no pós-operatório), mede a postura em cada quadro, compara com o
padrão esperado de cada exercício e gera alertas e um relatório automático com os desvios.

**Vídeo usado:** Tone and Tighten, *BEST Knee Strengthening Exercises for Beginners*
([YouTube](https://www.youtube.com/watch?v=rsSV_lqbEVo), 2026, 11 min 39 s). Licença padrão do YouTube: uso acadêmico,
com citação. Os trechos analisados estão em [docs/video_exploracao.md](docs/video_exploracao.md).

> **Aviso de direitos:** estão no repositório **por decisão do autor**, para que a banca reproduza a análise, o vídeo
> analisado (`data/videos/exercicio2.mp4`) e o anotado (`docs/demo/exercicio_anotado.mp4`), do canal Tone and Tighten, e o
> vídeo da primeira versão (`data/videos/exercicio.mp4`), do canal CUHNHS. A licença padrão do YouTube não autoriza
> redistribuição. Quem reutilizar o repositório deve removê-los ou obter permissão dos canais.

| Exercício | Trecho | Ângulo avaliado | Padrão esperado |
|---|---|---|---|
| A - agachamento na cadeira | 106-166 s | joelho | flexão até 100° e extensão a partir de 160° |
| B - levantamento terra em uma perna | 316-377 s | quadril | flexão até 130° e extensão a partir de 150° |
| C - ponte de glúteos | 390-420 s | quadril | subida a partir de 160° e descida até 145° |
| D - elevação da perna estendida | 600-656 s | joelho (conta pelo quadril) | joelho estendido (a partir de 145°) |

Um **contador de repetições** aparece em todos os exercícios, na janela ao vivo e no vídeo anotado.

Fluxo (um comando, 8 etapas impressas no terminal):

1. **Vídeo e modelos:** confere o vídeo e baixa o que faltar (modelo de pose do MediaPipe, pesos do YOLOv8n).
2. **Pose:** MediaPipe Pose Landmarker extrai 33 pontos do corpo (1 quadro a cada 2); ignora quadros escuros (fade) e pontos muito fora da imagem, e detecta cortes de câmera (repetições interrompidas por um corte são descartadas).
3. **Ângulos e repetições:** ângulo do joelho (quadril-joelho-tornozelo) ou do quadril (ombro-quadril-joelho), conforme o
   exercício (180° = estendido), suavizado por mediana móvel; picos e vales definem as repetições e as pausas.
4. **Cena:** YOLOv8n confirma a presença do paciente (e de objetos) 1 vez por segundo.
5. **Desvios:** regras comparam com o padrão esperado.
6. **Alertas:** os desvios viram `AnomalyEvent` (modalidade `video`) e passam pelo **mesmo motor de alertas** da Etapa 3;
   a Fisioterapia entra como destinatária extra.
7. **Vídeo anotado:** desenha perna, ângulo, contagem de repetições e faixa vermelha nos trechos com desvio.
8. **Relatório:** `relatorio_etapa1.md`, gráfico dos ângulos, JSON e CSV.

## Etapa 2 - Análise de Áudio (concluída)

Processa arquivos de áudio de consultas, cria eventos independentes de modalidade `audio` e envia os eventos ao mesmo
motor de alertas das demais etapas. A análise acústica e o léxico clínico são locais; transcrição e NLP podem usar
provedores locais, AWS ou Azure.

- **Acústica local:** energia RMS, pausas, taxa de fala aproximada, f0, jitter, shimmer, HNR e intensidade relativa.
- **Termos clínicos:** léxico pt-BR normalizado sem distinção de acentos ou caixa, com posições no texto.
- **Sentimento e frases-chave:** léxico local ou serviço NLP selecionado.
- **Privacidade:** `--no-cloud` impede chamadas remotas; o relatório informa se áudio ou transcrição saíram da máquina.
- **Limitação das regras:** características acústicas são heurísticas de triagem, não critérios diagnósticos; o proxy de
  taxa de fala e os limiares precisam de validação com dados representativos.

### Execução local

Coloque o áudio em `data/audio/` ou passe um caminho completo. O modo abaixo não exige credenciais nem envia áudio à nuvem:

```powershell
.venv\Scripts\python.exe pipeline_etapa2.py --audio data/audio/consulta.wav --no-cloud
```

Esse modo executa acústica e léxico local; sem um provedor de fala local, a transcrição fica explicitamente marcada como
não realizada. Para transcrever localmente, instale o extra Whisper (o primeiro uso pode baixar o modelo):

```powershell
.venv\Scripts\python.exe -m pip install ".[whisper]"
.venv\Scripts\python.exe pipeline_etapa2.py --audio data/audio/consulta.wav --no-cloud --provider-speech whisper
```

`--provider-nlp local` é equivalente ao léxico local. O áudio original deve permanecer fora do Git; `data/` e `outputs/`
são ignorados pelas regras do repositório.

### Provedores de nuvem

Copie `.env.example` para `.env` e preencha apenas os valores locais; `.env` é ignorado pelo Git. Para AWS, instale o
extra `.[aws]`, configure as credenciais pela cadeia padrão do boto3 (perfil, variáveis de ambiente ou IAM role) e
defina `AUDIO_BUCKET`. Para Azure, instale `.[azure]` e preencha as chaves/endpoint da Speech e Language.

```powershell
Copy-Item .env.example .env
.venv\Scripts\python.exe -m pip install ".[aws]"
.venv\Scripts\python.exe pipeline_etapa2.py --audio data/audio/consulta.wav
```

Os provedores são escolhidos por `AUDIO_PROVIDER_SPEECH` e `AUDIO_PROVIDER_NLP` no `.env`, ou pelas flags
`--provider-speech` e `--provider-nlp`; trocar de nuvem não exige alterar detectores ou pipelines. `--language`,
`--output-dir`, `--data-dir` e `--replay-delay` também estão disponíveis.

Para pt-BR, o caminho AWS usa Transcribe padrão e Comprehend padrão (sentimento/frases-chave), com vocabulário clínico
configurável e léxico local. Transcribe Medical é restrito a en-US/es-US; Comprehend Medical só faz extração médica em
inglês. A opção médica não deve ser ativada para pt-BR.

## Etapa 3 - Detecção de Anomalias (concluída)

As seções a seguir (dataset, arquitetura, uso, resultados) descrevem o que já está implementado.
Um único comando executa o fluxo completo, imprimindo cada passo no terminal:

1. Confere (e baixa, se faltar) o dataset MIMIC-IV Demo, validando o SHA256.
2. Carrega apenas as colunas e itens necessários.
3. Pré-processa: descarta artefatos, padroniza esquemas por modalidade.
4. Detecta anomalias em **sinais vitais**, **prescrições** e **movimentação**.
5. Transforma eventos em **alertas** priorizados, sem duplicidade, e define quem deve ser notificado.
6. Gera relatório técnico (Markdown), tabelas (CSV/JSONL/JSON) e gráficos por paciente.

## Dataset

**[MIMIC-IV Clinical Database Demo v2.2](https://physionet.org/content/mimic-iv-demo/2.2/)** (PhysioNet).

| Item | Valor |
|---|---|
| Acesso | Aberto (licença ODbL v1.0), sem credenciamento |
| Pacientes | **100** |
| Internações hospitalares | **275** |
| Estadias de UTI | **140** |
| `icu/chartevents` (sinais vitais, mobilidade, etc.) | **668.862** linhas |
| `hosp/prescriptions` | **18.087** linhas |
| Tamanho | ~16 MB (zip) |

O pipeline usa só uma parte dessas tabelas:

| Fonte | Registros selecionados | Úteis após limpeza |
|---|---|---|
| Sinais vitais (`chartevents`: FC, PAS, PAD, SpO2, FR) | 69.111 | **68.510** (59 leituras impossíveis descartadas) |
| Movimentação (`chartevents`: decúbito, posição, mobilidade JH-HLM) | - | **8.746** registros (5.999 reposicionamentos e 2.747 níveis de mobilidade) |
| Prescrições (`prescriptions`) | 18.087 | **14.410** ordens (soluções-base descartadas) |

O download é automático: se `data/` não existir, o pipeline baixa o zip, extrai e confere o `SHA256SUMS.txt`.

> **Nota:** as datas do MIMIC aparecem deslocadas (anos 2110 a 2150) por causa da desidentificação. É esperado.

## Pilha de tecnologia

| Tecnologia | Uso | Versão testada |
|---|---|---|
| Python | Linguagem | 3.12 |
| pandas | Manipulação de séries temporais e tabelas | 3.1.2 |
| NumPy | Cálculo numérico | 2.5.5 |
| soundfile | Decodificação e resampling do áudio local | 0.14.0 |
| scikit-learn | Isolation Forest (detecção multivariada) | 1.10.0 |
| matplotlib | Gráficos por paciente e dos ângulos (backend sem janela) | 3.11.2 |
| OpenCV | Leitura do vídeo e vídeo anotado | 5.1.0 |
| MediaPipe | Pose Landmarker (API `tasks`, 33 pontos; modelo `pose_landmarker_full`) | 1.3.0 |
| Ultralytics YOLOv8 (PyTorch, CPU) | Pessoas e objetos em cena (`yolov8n`) | 8.4.234 |
| pytest | Testes unitários | 9.2.0 |

AWS, Azure e faster-whisper são extras opcionais (`.[aws]`, `.[azure]`, `.[whisper]`). Dependências-base em
[requirements.txt](requirements.txt); configuração do pytest e extras em [pyproject.toml](pyproject.toml).

## Arquitetura

O código segue uma arquitetura em camadas, com contratos (`AnomalyDetector`, `AlertChannel`) que permitem adicionar
novos detectores e canais sem alterar o pipeline. Todos os limiares ficam em um único arquivo de configuração.

```mermaid
flowchart LR
    A[MIMIC-IV Demo<br/>csv.gz] --> B[Loader]
    B --> C[Pré-processamento<br/>vitais · prescrições · movimentação]
    C --> D1[Detectores de<br/>sinais vitais]
    C --> D2[Detector de<br/>prescrições]
    C --> D3[Detector de<br/>movimentação]
    D1 --> E[Motor de alertas]
    D2 --> E
    D3 --> E
    V[Vídeo<br/>mp4] --> P[Pose MediaPipe<br/>+ YOLOv8]
    P --> Q[Ângulos · repetições<br/>· pausas · desvios]
    Q --> E
    E --> F1[Console]
    E --> F2[alerts.jsonl]
    E --> G[Relatório + CSV + gráficos]
```

Decisões de projeto:

- **Evento x alerta:** toda técnica gera um `AnomalyEvent`. O motor de alertas decide o que vira alerta (severidade mínima
  MÉDIA), absorve eventos redundantes do mesmo sinal e atribui os destinatários. Isso evita fadiga de alarme.
- **Episódios:** leituras anômalas consecutivas (intervalo de até 4 h) viram um único evento.
- **Esquema padronizado de movimentação:** o detector consome `[subject_id, hadm_id, stay_id, time, kind, level]`.
  Hoje os dados vêm de registros de enfermagem; a análise de vídeo poderá produzir o mesmo esquema.
- **Vídeo como sensor independente:** a Etapa 1 gera `AnomalyEvent` de modalidade `video` para um paciente de demonstração
  *simulado* (o vídeo não traz dados clínicos) e usa o mesmo motor de alertas, sem alterar os detectores da Etapa 3.

## Estrutura do projeto

```
Fase-4---Tech-challenge/
├── pipeline_etapa1.py            # ponto de entrada: roda a Etapa 1 (vídeo) inteira
├── pipeline_etapa2.py            # ponto de entrada: roda a Etapa 2 (áudio)
├── pipeline_etapa3.py            # ponto de entrada: roda a Etapa 3 inteira
├── requirements.txt              # dependências
├── pyproject.toml                # configuração do pytest e metadados
├── .gitignore
├── .env.example                  # exemplo sem credenciais
├── src/
│   └── medmonitor/
│       ├── config/
│       │   └── settings.py       # caminhos, limiares clínicos e parâmetros dos detectores
│       ├── core/
│       │   ├── models.py         # AnomalyEvent, Alert, Severity, Modality
│       │   ├── interfaces.py     # contratos AnomalyDetector e AlertChannel
│       │   ├── stats.py          # z-score robusto (MAD) e agrupamento em episódios
│       │   └── formatting.py     # formatação de números e ícones do terminal
│       ├── data/
│       │   ├── dataset.py        # download + verificação SHA256 do dataset
│       │   └── mimic_loader.py   # leitura das tabelas (em blocos)
│       ├── preprocessing/
│       │   ├── vitals.py         # sinais vitais: limpeza e padronização
│       │   ├── prescriptions.py  # prescrições: dose, unidade, via
│       │   └── movement.py       # movimentação: reposicionamento e mobilidade
│       ├── detectors/
│       │   ├── audio_detector.py        # eventos vocais, provedores injetados e guarda de nuvem
│       │   ├── vitals_rules.py          # faixas clínicas
│       │   ├── vitals_zscore.py         # z-score robusto vs. linha de base do paciente
│       │   ├── vitals_multivariate.py   # Isolation Forest
│       │   ├── prescription_detector.py # saltos e outliers de dose, rajadas de drogas
│       │   └── movement_detector.py     # imobilidade, queda de mobilidade, agitação
│       ├── alerts/
│       │   ├── engine.py         # prioriza, deduplica e define destinatários
│       │   └── channels.py       # canais: console e JSONL
│       ├── video/
│       │   ├── reader.py         # leitura do vídeo (trecho e salto de quadros)
│       │   ├── pose.py           # MediaPipe: download do modelo e 33 pontos por quadro
│       │   ├── angles.py         # ângulo do joelho, perna visível, suavização, velocidade
│       │   ├── repetitions.py    # repetições (picos/vales) e pausas
│       │   ├── analysis.py       # análise de um exercício (usada no resultado e no contador ao vivo)
│       │   ├── objects.py        # YOLOv8: pessoas, objetos e ausência do paciente
│       │   ├── deviations.py     # regras de desvio por exercício
│       │   ├── events.py         # desvio -> AnomalyEvent (modalidade video)
│       │   ├── annotate.py       # vídeo anotado e desenhos ao vivo
│       │   ├── viewer.py         # janela ao vivo (OpenCV)
│       │   ├── results.py        # ExerciseResult (estrutura compartilhada)
│       │   └── report.py         # gráfico, JSON, CSV e relatorio_etapa1.md
│       ├── audio/
│       │   ├── acoustic.py       # decodificação e features acústicas locais
│       │   ├── ports.py          # contratos de transcrição e análise textual
│       │   ├── terms.py          # léxico pt-BR e posições dos termos
│       │   └── providers/        # AWS, Azure, Whisper local e léxico local
│       ├── reporting/
│       │   ├── audio_writer.py   # relatório e artefatos da Etapa 2
│       │   ├── writer.py         # relatório .md, CSV e JSON de resumo
│       │   ├── plots.py          # linha do tempo por paciente
│       │   └── labels.py         # rótulos legíveis dos tipos de evento
│       └── pipelines/
│           ├── audio_pipeline.py    # orquestra a Etapa 2
│           ├── anomaly_pipeline.py  # orquestra as 8 etapas da Etapa 3
│           ├── video_pipeline.py    # orquestra as 8 etapas da Etapa 1
│           └── console.py           # formatação de terminal compartilhada
├── docs/audio_arquitetura.md     # fluxo e equivalência Azure/AWS
├── docs/video_exploracao.md      # vídeo escolhido, fonte, trechos e decisões
├── tests/                        # 95 testes (pytest)
├── data/
│   ├── raw/mimic-iv-clinical-database-demo-2.2/   # MIMIC-IV Demo (versionado, licença ODbL)
│   ├── videos/exercicio2.mp4                      # vídeo analisado (versionado; veja o aviso de direitos)
│   └── models/                                    # modelos de IA, baixados sozinhos (ignorado pelo git)
├── docs/demo/exercicio_anotado.mp4               # vídeo anotado gerado pela Etapa 1 (versionado)
└── outputs/etapa1/, etapa2/, etapa3/ # resultados gerados (ignorados pelo git)
```

## Começando

### Pré-requisitos

- Python 3.12 (testado nesta versão; versões muito recentes podem não ter pacotes prontos para as bibliotecas de ML)
- Acesso à internet na primeira execução (Etapa 3: ~16 MB do dataset; Etapa 1: ~9 MB do modelo de pose e ~6 MB dos pesos do YOLOv8n)
- O MIMIC-IV Demo e o vídeo da Etapa 1 já vêm no repositório (`data/`); só os modelos de IA são baixados, pela própria
  pipeline. Fonte e trechos do vídeo: [docs/video_exploracao.md](docs/video_exploracao.md)

### Instalação

No Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Em Linux/macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Executar

Etapa 1 (análise de vídeo):

```powershell
.venv\Scripts\python.exe pipeline_etapa1.py
```

| Opção | Efeito |
|---|---|
| `--no-show` | Não abre a janela ao vivo (por padrão ela mostra a pose, o YOLO e o vídeo anotado; `q` ou `Esc` a fecha sem parar a análise) |
| `--no-video` | Pula o vídeo anotado (bem mais rápido) |
| `--video ARQUIVO` | Analisa outro arquivo de `data/videos` (os trechos dos exercícios ficam em `config/settings.py`) |
| `--replay-delay 0.5` | Simula tempo real, com 0,5 s entre cada alerta |
| `--data-dir DIR` / `--output-dir DIR` | Pastas de dados (`./data`) e de saída (`./outputs/etapa1`) |

A execução leva cerca de 45 s em CPU. Etapa 3 (detecção de anomalias):

```powershell
.venv\Scripts\python.exe pipeline_etapa3.py
```

Opções:

| Opção | Efeito |
|---|---|
| `--replay-delay 0.5` | Simula tempo real, com 0,5 s entre cada alerta |
| `--no-plots` | Pula a geração de gráficos |
| `--data-dir DIR` | Pasta de dados (padrão: `./data`) |
| `--output-dir DIR` | Pasta de saída (padrão: `./outputs/etapa3`) |

A execução completa da Etapa 3 leva cerca de 5 segundos.

> **Aviso (Windows):** se o Controle de Aplicativos bloquear uma DLL/extensão nativa, repetir a execução não resolve a
> política. Consulte o log **CodeIntegrity/Operational** e use um pacote aprovado ou ajuste a política somente se você
> administra o dispositivo e aceita a redução de proteção.

## Como funcionam os detectores

### Análise de vídeo (Etapa 1)

| Regra | Como funciona |
|---|---|
| **Flexão insuficiente** | Em cada repetição, a flexão máxima deve chegar ao alvo (<= 110°). Déficit > 30° = ALTA, 6 a 30° = MÉDIA, até 5° = BAIXA |
| **Extensão incompleta** | A extensão deve voltar perto do alvo; faltar mais de 10° = MÉDIA |
| **Movimento brusco** | Velocidade angular máxima da repetição > 220°/s (repetições normais chegam a ~195°/s); >= 330°/s = ALTA |
| **Pausa longa** | Joelho dentro de 6° por mais de 8 s (> 16 s = ALTA) |
| **Fadiga** | Amplitude das últimas repetições cai >= 20% em relação às primeiras (>= 3 repetições); >= 35% = ALTA |
| **Perda de extensão** (exercício estático) | Joelho abaixo de 150° por 2 s ou mais |
| **Paciente fora de cena** | Nenhuma pessoa detectada pelo YOLO por 3 s ou mais = ALTA |
| **Nenhuma repetição** | Exercício dinâmico sem repetição detectada = ALTA |

Todos os limiares ficam em `VideoConfig` (`config/settings.py`) e foram calibrados neste vídeo, não em pacientes.

### Sinais vitais (FC, pressão sistólica/diastólica, SpO2, frequência respiratória)

| Técnica | Como funciona |
|---|---|
| **Faixas clínicas** | Limiares de alerta e crítico por sinal. A severidade depende da persistência: leitura crítica isolada = ALTA (confirmar); 2 ou mais críticas = CRÍTICA |
| **Z-score robusto** | Mediana/MAD sobre janela deslizante de 24 leituras *passadas* do próprio paciente; marca mudanças bruscas dentro da faixa clínica (limiar 5,0) |
| **Isolation Forest** | Aprendizado não supervisionado sobre o vetor horário (FC, PAS, PAD, SpO2, FR); 200 árvores, contaminação de 1%; explica quais sinais mais se desviam |

Limiares clínicos configurados:

| Sinal | Alerta (baixo / alto) | Crítico (baixo / alto) |
|---|---|---|
| FC (bpm) | < 50 / > 120 | < 40 / > 140 |
| PAS (mmHg) | < 90 / > 180 | < 80 / > 200 |
| PAD (mmHg) | < 40 / > 110 | < 30 / > 120 |
| SpO2 (%) | < 92 / - | < 88 / - |
| FR (irpm) | < 8 / > 30 | < 6 / > 35 |

### Evolução de prescrições

| Técnica | Como funciona |
|---|---|
| **Salto de dose** | Razão entre ordens consecutivas do mesmo medicamento, formulário e via (>= 2x ou <= 1/2). Medicamentos de alta vigilância (insulina, heparina, opioides, etc.) sobem de severidade antes |
| **Dose atípica** | Z-score robusto do log da dose contra todas as ordens do medicamento (mín. 30 ordens) |
| **Rajada de medicamentos** | Dia com número anormal de medicamentos novos na internação (>= 10 e z >= 4,5) |

Ordens por PCA, infusão contínua e epidural ficam fora da análise de dose: nelas o campo de dose traz o conteúdo da bolsa,
não a dose administrada.

### Movimentação

| Técnica | Como funciona |
|---|---|
| **Imobilidade prolongada** | Intervalo > 8 h sem reposicionamento registrado (>= 12 h = ALTA); só estadias com pelo menos 6 registros |
| **Queda de mobilidade** | Queda de >= 2 níveis na escala JH-HLM em até 24 h (>= 3 níveis = MÉDIA) |
| **Movimentação intensa** | Muitos registros de posição/atividade em 1 h (possível agitação; fica só como observação) |

### Severidade e destinatários

| Severidade | Vira alerta? | Notificados |
|---|---|---|
| BAIXA | Não (fica como observação em `anomalies.csv`) | - |
| MÉDIA | Sim | Enfermagem |
| ALTA | Sim | Enfermagem, Médico plantonista |
| CRÍTICA | Sim | Médico plantonista, Enfermagem, Coordenação clínica |

Alertas de prescrição também notificam a **Farmácia clínica**.

## Resultados

### Etapa 1 - Análise de vídeo

| Exercício | Repetições | Ângulo (mín. a máx.) | Desvios |
|---|---|---|---|
| A - agachamento na cadeira | 12 | joelho 74° a 174° | 0 |
| B - levantamento terra em uma perna | 11 | quadril 66° a 178° | 0 |
| C - ponte de glúteos | 7 | quadril 124° a 179° | 0 |
| D - elevação da perna estendida | 16 | joelho 135° a 177° (quedas curtas, abaixo de 2 s) | 0 |

O vídeo mostra um profissional executando os exercícios corretamente: **0 desvios e 0 alertas é o resultado esperado**. As
regras de desvio e a cadeia até o alerta são exercitadas nos testes com poses sintéticas (sessão saudável, fadiga, flexão
curta). Pessoa presente em 205/205 amostras do YOLOv8.

Validação contra os quadros reais: a inspeção revelou que um corte de câmera criava uma repetição falsa (agora
descartada) e que, na elevação da perna, a escolha automática da perna dependia de um empate (agora fixada).

### Etapa 3 - Detecção de anomalias

Execução sobre o dataset completo:

| Métrica | Valor |
|---|---|
| Eventos detectados | 2.833 (1.525 vitais, 1.178 prescrições, 130 movimentação) |
| Eventos de baixa severidade (só observação) | 1.947 |
| Eventos redundantes absorvidos | 78 |
| **Alertas gerados** | **808** |
| Alertas CRÍTICOS / ALTOS / MÉDIOS | 121 / 366 / 321 |
| Alertas por área | 629 sinais vitais, 92 prescrições, 87 movimentação |

Exemplos de alertas gerados:

```
🔴 ALR-00027 | 2115-10-09 19:01 | paciente 10038081
   Pressão diastólica baixa: 27 mmHg (10 crítica(s) de 86 alterada(s); limiar crítico 30)
   📣 Notifica: Médico plantonista, Enfermagem, Coordenação clínica
🔴 ALR-00046 | 2116-03-07 04:00 | paciente 10035631
   Frequência cardíaca alta: 174 bpm (18 crítica(s) de 21 alterada(s); limiar crítico 140)
```

## Saídas geradas

Etapa 1, em `outputs/etapa1/` (ignorado pelo git):

| Arquivo | Conteúdo |
|---|---|
| `relatorio_etapa1.md` | Relatório técnico: vídeo, método, repetições, desvios, alertas, cena e limitações |
| `angulos.png` | Ângulo do joelho ao longo do tempo, com alvos, repetições e desvios |
| `exercicio_anotado.mp4` | Vídeo com perna, ângulo, repetições e desvios desenhados (reescrito a cada execução; uma cópia fixa está em `docs/demo/`) |
| `desvios.csv`, `alerts.jsonl`, `summary.json` | Desvios, alertas e contagens consolidadas |

Etapa 2, em `outputs/etapa2/` (ignorado pelo git):

| Arquivo | Conteúdo |
|---|---|
| `relatorio_etapa2.md` | Arquivo, duração, provedores, limiares, termos, sentimento, alertas e privacidade |
| `transcricao.json` | Texto, idioma, provedor e segmentos (ou indicação de não transcrição) |
| `eventos_voz.csv` | Eventos acústicos, termos críticos e sentimento |
| `alerts.jsonl` | Alertas processados pelo motor compartilhado |
| `summary.json` | Contagens, provedores e envio de dados |
| `features_acusticas.json` | Features medidas e limiares usados |

Etapa 3, em `outputs/etapa3/` (ignorado pelo git):

| Arquivo | Conteúdo |
|---|---|
| `relatorio_etapa3.md` | Relatório técnico: dados, técnicas, resultados, exemplos e limitações |
| `alerts.jsonl` | Todos os alertas, um JSON por linha |
| `anomalies.csv` | Todos os eventos, inclusive os de baixa severidade |
| `summary.json` | Contagens consolidadas |
| `plots/estadia_<id>.png` | Linha do tempo das 3 internações com mais eventos graves |

## Limitações conhecidas

- **Áudio (Etapa 2):** heurísticas acústicas e léxico são experimentais e não substituem avaliação clínica; a taxa de
  fala acústica é um proxy de picos de energia. A extração de f0/jitter/shimmer depende da qualidade do sinal.
- O modo local sem `--provider-speech whisper` gera os artefatos acústicos e de alertas, mas não transcreve.
- AWS Transcribe Medical e Comprehend Medical têm as limitações de idioma descritas acima; testes automatizados usam
  clientes fake e não validam a qualidade clínica dos serviços.
- O demo tem 100 pacientes e sinais vitais **horários**, não ondas contínuas.
- Os limiares são genéricos de UTI adulta e não substituem protocolos institucionais.
- Movimentação vem de registros de enfermagem (proxy): "sem reposicionamento registrado" indica ausência de registro,
  não prova de imobilidade.
- Leituras isoladas e fisiologicamente suspeitas (ex.: SpO2 98 -> 50 -> 100 em 2 h) podem ser artefato de sensor; ficam
  como "confirmar" (ALTA), nunca CRÍTICA.
- **Vídeo (Etapa 1):** uma perna é analisada por vez (vista lateral), sem cálculo de simetria; o ângulo é 2D e subestima
  rotações fora do plano; o vídeo é editado, então cortes de câmera podem descartar repetições, e o modelo às vezes
  confunde os dois joelhos por instantes.
- **YOLOv8** usa as classes COCO: detecta pessoas e móveis (a cadeira chegou a ser classificada como mesa), mas não
  instrumentos cirúrgicos nem uma "área crítica" de centro cirúrgico; aqui confirma a presença do paciente.
- O "paciente" do vídeo (id `9000001`) e o horário da sessão são **declarados** para a demonstração; o vídeo não traz dados clínicos.
- O dataset não tem rótulos de anomalia, então não há métricas supervisionadas (precisão/recall). A validação foi
  qualitativa, conferindo alertas de exemplo contra os dados brutos.

## Testes

102 testes com **pytest**: regras de negócio das Etapas 1 e 3 e testes da Etapa 2 para contratos, acústica, léxico,
eventos, guardas de privacidade, provedores fake, fixtures AWS e pipeline local. Nenhum teste chama serviços de nuvem.

```powershell
.venv\Scripts\python.exe -m pytest
```

## Alternativas gratuitas de nuvem e execução local

- **Google Cloud:** Speech-to-Text e Natural Language oferecem franquias gratuitas; há suporte a pt-BR.
- **Microsoft Azure:** Speech no plano F0 e Text Analytics oferecem franquias gratuitas; é o provedor do enunciado original.
- **AWS Free Tier:** a referência do desafio cita 60 minutos/mês de Transcribe e 50 mil unidades/mês de Comprehend por
  12 meses.
- **IBM Watson:** planos Lite de Speech to Text e Natural Language Understanding com limites mensais reduzidos.
- **Hugging Face Inference API:** pode oferecer crédito mensal gratuito para Whisper e modelos de NLP.
- **Local e sem custo por chamada:** faster-whisper, Whisper.cpp, Vosk, spaCy com léxico próprio e Ollama; opção preferível
  quando houver dados de pacientes.

> Franquias e preços mudam com frequência. Consulte as páginas oficiais de preços antes de fixar números em relatórios
> ou assumir que um plano gratuito continua disponível.

## Contribuição

Os commits seguem o padrão **Conventional Commits**, com uma responsabilidade por commit:

| Prefixo | Uso |
|---|---|
| `feat:` | Nova funcionalidade |
| `fix:` | Correção de bug |
| `docs:` | Documentação |
| `test:` | Testes |
| `chore:` | Configuração e manutenção |
| `refactor:` | Mudança de código sem alterar comportamento |

A Etapa 1 foi entregue passo a passo, com escopo e número do passo, por exemplo
`feat(etapa1-fase-7): detecção de repetições e pausas na série do ângulo do joelho`.

Para adicionar uma nova técnica de detecção, implemente `AnomalyDetector` (em `core/interfaces.py`), registre-a no
pipeline e ajuste os parâmetros em `config/settings.py`. Para um novo canal de notificação (e-mail, Teams), implemente
`AlertChannel`.
