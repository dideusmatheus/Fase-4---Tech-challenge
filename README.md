# MedMonitor - Monitoramento Multimodal de Pacientes

Projeto do **Tech Challenge - Fase 4** (FIAP Pós Tech, IA para Devs - AI Text & Media). O objetivo é monitorar
continuamente pacientes por meio de dados multimodais (texto, áudio e vídeo) para identificar sinais precoces de risco
e alertar a equipe médica.

O desafio é dividido em três entregas técnicas:

A numeração segue a ordem do enunciado do desafio:

| Etapa | Escopo | Status |
|---|---|---|
| 1. Análise de Vídeo | Postura e eventos fora do padrão em vídeos clínicos (MediaPipe como alternativa leve ao OpenPose, e YOLOv8) | Planejada |
| 2. Análise de Áudio | Voz do paciente, transcrição e termos críticos/sentimento com Azure Speech to Text e Azure Text Analytics | Planejada |
| **3. Detecção de Anomalias** | Sinais vitais, evolução de prescrições e movimentação do paciente, com alertas automáticos | **Concluída** (este repositório) |

> **Nota:** a Etapa 3 foi desenvolvida primeiro porque roda 100% local e **não precisa de chave de API**.
> O Azure só entra na Etapa 2.

## Sumário

- [Etapa 1 - Análise de Vídeo](#etapa-1---análise-de-vídeo-planejada)
- [Etapa 2 - Análise de Áudio](#etapa-2---análise-de-áudio-planejada)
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

## Etapa 1 - Análise de Vídeo (planejada)

Processa vídeos clínicos (sessões de fisioterapia ou cirurgias gravadas) para detectar movimentos ou eventos fora do
padrão esperado e gerar relatórios automáticos com os desvios.

- **Postura:** MediaPipe Pose (alternativa leve ao OpenPose, sem chave de API) para ângulos articulares, amplitude,
  simetria e pausas.
- **Objetos e áreas críticas:** YOLOv8.
- **Entrada:** vídeos em `data/videos/` (pasta ignorada pelo git).
- **Integração:** os eventos entram no mesmo motor de alertas da Etapa 3.

## Etapa 2 - Análise de Áudio (planejada)

Processa áudios de consultas médicas.

- **Alterações vocais** (cansaço, dificuldade respiratória): análise local do sinal de voz, sem Azure.
- **Azure Speech to Text:** transcrição da fala.
- **Azure Text Analytics (Azure AI Language):** termos críticos e sentimento sobre o texto transcrito.
- **Configuração:** exige chave e região do Azure, que devem ficar em um arquivo `.env` (ignorado pelo git).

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
| scikit-learn | Isolation Forest (detecção multivariada) | 1.10.0 |
| matplotlib | Gráficos por paciente (backend sem janela) | 3.11.2 |
| pytest | Testes unitários | 9.2.0 |

Dependências declaradas em [requirements.txt](requirements.txt); configuração do pytest em [pyproject.toml](pyproject.toml).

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
    E --> F1[Console]
    E --> F2[alerts.jsonl]
    E --> G[Relatório + CSV + gráficos]
```

Decisões de projeto:

- **Evento x alerta:** toda técnica gera um `AnomalyEvent`. O motor de alertas decide o que vira alerta (severidade mínima
  MÉDIA), absorve eventos redundantes do mesmo sinal e atribui os destinatários. Isso evita fadiga de alarme.
- **Episódios:** leituras anômalas consecutivas (intervalo de até 4 h) viram um único evento.
- **Esquema padronizado de movimentação:** o detector consome `[subject_id, hadm_id, stay_id, time, kind, level]`.
  Hoje os dados vêm de registros de enfermagem; na Etapa 1 a análise de vídeo deve produzir o mesmo esquema.

## Estrutura do projeto

```
Fase-4---Tech-challenge/
├── pipeline_etapa3.py            # ponto de entrada: roda a Etapa 3 inteira
├── requirements.txt              # dependências
├── pyproject.toml                # configuração do pytest e metadados
├── .gitignore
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
│       │   ├── vitals_rules.py          # faixas clínicas
│       │   ├── vitals_zscore.py         # z-score robusto vs. linha de base do paciente
│       │   ├── vitals_multivariate.py   # Isolation Forest
│       │   ├── prescription_detector.py # saltos e outliers de dose, rajadas de drogas
│       │   └── movement_detector.py     # imobilidade, queda de mobilidade, agitação
│       ├── alerts/
│       │   ├── engine.py         # prioriza, deduplica e define destinatários
│       │   └── channels.py       # canais: console e JSONL
│       ├── reporting/
│       │   ├── writer.py         # relatório .md, CSV e JSON de resumo
│       │   ├── plots.py          # linha do tempo por paciente
│       │   └── labels.py         # rótulos legíveis dos tipos de evento
│       └── pipelines/
│           └── anomaly_pipeline.py  # orquestra as 8 etapas
├── tests/                        # 18 testes unitários (pytest)
├── data/                         # dataset baixado (ignorado pelo git)
└── outputs/etapa3/               # resultados gerados (ignorado pelo git)
```

## Começando

### Pré-requisitos

- Python 3.12 (testado nesta versão; versões muito recentes podem não ter pacotes prontos para as bibliotecas de ML)
- Acesso à internet na primeira execução (download de ~16 MB)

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

A execução completa leva cerca de 5 segundos.

> **Aviso (Windows):** em algumas máquinas, o Controle de Aplicativo do Windows bloqueia na primeira importação
> DLLs de bibliotecas como scikit-learn e Pillow (erro "uma política de Controle de Aplicativo bloqueou este arquivo").
> Se acontecer, execute o comando novamente; em geral passa na segunda ou terceira tentativa.

## Como funcionam os detectores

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

Tudo em `outputs/etapa3/` (ignorado pelo git):

| Arquivo | Conteúdo |
|---|---|
| `relatorio_etapa3.md` | Relatório técnico: dados, técnicas, resultados, exemplos e limitações |
| `alerts.jsonl` | Todos os alertas, um JSON por linha |
| `anomalies.csv` | Todos os eventos, inclusive os de baixa severidade |
| `summary.json` | Contagens consolidadas |
| `plots/estadia_<id>.png` | Linha do tempo das 3 internações com mais eventos graves |

## Limitações conhecidas

- O demo tem 100 pacientes e sinais vitais **horários**, não ondas contínuas.
- Os limiares são genéricos de UTI adulta e não substituem protocolos institucionais.
- Movimentação vem de registros de enfermagem (proxy): "sem reposicionamento registrado" indica ausência de registro,
  não prova de imobilidade. A Etapa 1 (vídeo) trará a medição por imagem.
- Leituras isoladas e fisiologicamente suspeitas (ex.: SpO2 98 -> 50 -> 100 em 2 h) podem ser artefato de sensor; ficam
  como "confirmar" (ALTA), nunca CRÍTICA.
- O dataset não tem rótulos de anomalia, então não há métricas supervisionadas (precisão/recall). A validação foi
  qualitativa, conferindo alertas de exemplo contra os dados brutos.

## Testes

18 testes unitários com **pytest**, cobrindo as regras de negócio: estatística, faixas clínicas, prescrições,
movimentação e motor de alertas.

```powershell
.venv\Scripts\python.exe -m pytest
```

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

Para adicionar uma nova técnica de detecção, implemente `AnomalyDetector` (em `core/interfaces.py`), registre-a no
pipeline e ajuste os parâmetros em `config/settings.py`. Para um novo canal de notificação (e-mail, Teams), implemente
`AlertChannel`.
