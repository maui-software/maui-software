# 10 — Uso de GPU

Legenda em [README.md](README.md). Substitui e detalha `ARQ-10`, que nesta
revisão sobe de prioridade.

**Decisões do usuário (2026-12-23):**

- deve funcionar com qualquer GPU, não só NVIDIA;
- **os ambientes que não forem NVIDIA ficam marcados como "não validado"** até
  haver teste em hardware real (`GPU-05`, `GPU-07`).

## Resposta direta

- **Hoje: não.** Todo o cálculo passa pelo `scikit-maad`, que é numpy e scipy
  puros. Não há nenhum caminho de GPU, e nenhuma biblioteca de GPU (torch, cupy,
  jax) está instalada nos ambientes desta máquina.
- **Dá para usar, e vale a pena,** desde que:
  - a GPU seja opcional e detectada automaticamente;
  - o código não dependa de um fabricante;
  - o desenho respeite três restrições:
    - a GPU só é eficiente **em lotes**;
    - o contexto de GPU não sobrevive a `fork`;
    - a VRAM (8 GB aqui) limita quantos processos podem usar a GPU ao mesmo
      tempo.
- **Como atender todos os fabricantes:**
  - o maui escreve o caminho numérico uma única vez, contra o **padrão Array
    API** (via `array-api-compat`, 0,1 MB, Python puro);
  - **não depende de nenhuma biblioteca de GPU**: em tempo de execução, usa a
    que estiver instalada.

## 1. Onde está o custo (medido, 1 min de áudio a 48 kHz, 1 núcleo)

| Etapa (pipeline dos exemplos da lib)                                 | Tempo               | Pode ir para a GPU?                     |
| -------------------------------------------------------------------- | ------------------- | --------------------------------------- |
| `sound.spectrogram` modo PSD (STFT)                                  | 0,083 s             | sim (FFT em lote)                       |
| `sound.spectrogram` modo amplitude (2ª STFT, redundante, `PERF-A05`) | 0,093 s             | eliminar; derivar da 1ª                 |
| `sound.median_equalizer` (mediana por linha)                         | 0,154 s             | sim (ordenação em lote)                 |
| `util.power2dB`                                                      | 0,005 s             | sim                                     |
| Índices (ACI, spectral_events, spectral_activity)                    | 0,064 s             | sim, com reimplementação (GPU-A abaixo) |
| **Total**                                                            | **cerca de 0,39 s** | cerca de 84% é STFT e equalização       |

## 2. Hardware disponível nesta máquina

| Item          | Valor                                                           | Implicação                                                                                                                     |
| ------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| GPU           | GeForce RTX 5060, 8 GB, compute capability **12.0 (Blackwell)** | exige builds recentes: PyTorch com CUDA ≥12.8, ou CuPy com suporte a sm_120 (⚠️ confirmar as versões mínimas na implementação) |
| Driver / CUDA | 595.112.07 / runtime até CUDA 13.2                              | ok para os wheels atuais `cuda12x`/`cuda13x`                                                                                   |
| Transferência | 1 min de espectrograma float32 (512 × 5.624) ≈ 11,5 MB          | menos de 1 ms em PCIe 5.0 x8 (⚠️ medir), ou seja desprezível                                                                   |

**Limite de validação:** só há NVIDIA aqui. AMD, Apple e Intel precisam de
hardware de terceiros, seja de colaboradores ou de runners alugados. Ver
`GPU-06`.

## 3. Por que apareceu o PyTorch, e por que ele não é obrigatório

**Não existe uma biblioteca leve, com API no estilo numpy, que rode em GPUs de
todos os fabricantes.** Cobertura de cada backend (dez/2026, ⚠️ conferir na
implementação):

| Backend                       | NVIDIA                               | AMD                                   | Apple Silicon               | Intel GPU          | Como instala                                                        |
| ----------------------------- | ------------------------------------ | ------------------------------------- | --------------------------- | ------------------ | ------------------------------------------------------------------- |
| _Status de validação no maui_ | _validável nesta máquina_            | _**não validado**_                    | _**não validado**_          | _**não validado**_ |                                                                     |
| NumPy (CPU)                   | —                                    | —                                     | —                           | —                  | sempre presente                                                     |
| **CuPy** 14.3                 | sim (`cupy-cuda12x`, `cupy-cuda13x`) | ROCm, só Linux, ⚠️ experimental       | não                         | não                | pip, de 93 a 182 MB                                                 |
| **PyTorch** 2.16              | sim (CUDA)                           | ROCm no Linux (⚠️ Windows em preview) | **sim (MPS)**               | sim (XPU) ⚠️       | pip, mas cada plataforma tem índice próprio; de cerca de 0,5 a 3 GB |
| JAX 0.12                      | sim                                  | ROCm ⚠️                               | `jax-metal` ⚠️ experimental | não                | pip; exige Python ≥3.12                                             |
| dpnp (Intel)                  | não                                  | não                                   | não                         | sim                | pip ou conda                                                        |
| MLX                           | não                                  | não                                   | sim                         | não                | pip; API própria, fora do padrão Array API ⚠️                       |

- **O PyTorch apareceu na revisão anterior porque é o único pacote que hoje
  alcança os quatro fabricantes.** No Mac, é a única opção madura.
- **Ele entra como backend opcional, não como dependência.**
  - O maui nunca importa `torch` se o usuário não o tiver instalado.
  - Quem tem NVIDIA pode usar só o CuPy, que é bem menor.
- O mesmo código serve aos dois (e a qualquer outro backend compatível com o
  padrão) porque é escrito contra o **Array API** (`xp = array_namespace(x)`).

## 4. Estratégias

### GPU-A · Pipeline completo em Array API

- Reimplementar no maui o pré-processamento e os índices mais usados (ACI,
  ENT/H, EVN, ACT, ADI, AEI, BI, NDSI, ...) em Array API. O mesmo código roda
  com numpy (CPU), CuPy, PyTorch, JAX ou dpnp.
- **Validar contra o maad** com testes de referência e tolerância documentada
  (`rtol`). Todos os backends usam float32, e o maad usa float64.
- **Prós:** ganho máximo, um código só e independência do maad no caminho
  crítico.
- **Contras:** reimplementar e manter índices científicos, com risco de
  divergência numérica. Exige uma suíte de validação forte.

### GPU-B · Híbrido: STFT e equalização em Array API, índices do maad na CPU (recomendado como 1º passo)

- O pré-cálculo (`ARQ-07`) ganha `device` e `backend`. A STFT em lote (todas as
  janelas do arquivo de uma vez) e a equalização por mediana rodam no
  dispositivo. O resultado volta como numpy, e os índices continuam no maad.
- **É pouco código:**
  - enquadramento das janelas;
  - `xp.fft.rfft`;
  - `abs²`;
  - mediana por linha;
  - conversão para dB.
- **Ganho estimado:** de 0,39 para cerca de 0,08 a 0,10 s por minuto e por
  worker, ou seja **cerca de 4×** (⚠️ estimativa; medir em CUDA e, quando houver
  hardware, em MPS e ROCm).
- **Prós:** os resultados dos índices continuam os do maad (só o espectrograma
  muda de precisão), e é fácil de validar.
- Depois, migrar índice por índice para Array API (GPU-A), guiado por profiling.

### GPU-C · Bibliotecas prontas de espectrograma (torchaudio, nnAudio)

- **Não recomendado:** prende a um backend (torch), acrescenta dependências
  pesadas e não substitui a equalização nem os índices.

## 5. Restrições de desenho

### GPU-01 · Lacunas do padrão Array API e o shim por backend

O padrão cobre a FFT (extensão `fft`), a ordenação, as reduções e a aritmética.
O que falta fica num módulo pequeno, `maui/_backend.py`, com uma implementação
por backend:

| Necessidade                       | NumPy / CuPy                  | PyTorch                                                                                        | Observação                                                                                                      |
| --------------------------------- | ----------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Enquadramento das janelas da STFT | `sliding_window_view`         | `Tensor.unfold`                                                                                | não faz parte do padrão                                                                                         |
| Mediana por linha                 | `xp.sort` mais o meio         | idem                                                                                           | **não usar `torch.median`**: ele devolve o elemento inferior, não a média dos dois centrais, e diverge do numpy |
| Memória livre                     | `cupy.cuda.Device().mem_info` | `torch.cuda.mem_get_info` (CUDA e ROCm), `torch.mps.recommended_max_memory` ⚠️, `torch.xpu` ⚠️ | para o `gpu_batch="auto"`                                                                                       |
| Sincronizar e copiar para numpy   | `cupy.asnumpy`                | `.cpu().numpy()`                                                                               |                                                                                                                 |
| Precisão                          | float32                       | float32 (**o MPS não tem float64**)                                                            | todo o caminho em float32                                                                                       |

- Para garantir que o código só usa o padrão, a CI roda o caminho em Array API
  também com `array-api-strict` (a implementação de referência do padrão), sem
  GPU.

### GPU-02 · Lotes, não janela a janela

- STFTs de 1 janela por vez subutilizam a GPU. A unidade de trabalho na GPU deve
  ser um **lote de janelas**: todas as janelas de um arquivo, ou de vários
  arquivos pequenos.
- Exemplo: 60 janelas × 512 × 5.624 × 4 B = 691 MB por array. Com os
  intermediários (potência, equalização, dB), cerca de 2,5 GB cabem nos 8 GB.
- `gpu_batch="auto"` é calculado a partir da memória livre informada pelo shim
  (`GPU-01`).

### GPU-03 · GPU e processos

- O contexto de GPU (CUDA, ROCm ou MPS) não sobrevive a `fork`. Os workers que
  usam GPU nascem por `spawn`, que é o padrão do `dask.distributed`
  (`11-execucao-distribuida.md`).
- Cada processo com um contexto de GPU consome VRAM extra (⚠️ cerca de 300 a 500
  MB em CUDA; medir). Com 8 GB, cabem **1 ou 2 processos de GPU**, e não 16.
- **Desenho com o executor de `11`:**
  - as tasks de GPU levam a anotação `resources={"GPU": 1}`, e só 1 ou 2 workers
    anunciam esse recurso;
  - os outros workers fazem leitura, decodificação e índices na CPU;
  - o mecanismo é o mesmo num cluster com nós de GPU, e não depende do
    fabricante.
- **Alternativa mais simples para começar:** no modo GPU, `n_workers` = 1 ou 2
  processos fazendo o pipeline inteiro, com STFT em lote na GPU e índices na CPU
  usando um pool de threads interno (⚠️ medir quanto os índices do maad liberam
  o GIL).

### GPU-04 · Onde compensa (estimativas para 1 TB nesta máquina)

| Cenário                                                | Gargalo                                   | Ganho esperado com GPU                                                                                     |
| ------------------------------------------------------ | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Dados no HDD, escala de 1 min                          | I/O (cerca de 1,9 h por TB)               | pequeno. O tempo total continua em cerca de 2 h                                                            |
| Dados no NVMe, escala de 1 min                         | CPU (cerca de 2 a 3 h com 8 a 12 workers) | cerca de 3 a 4×, ou seja **cerca de 40 a 60 min** (⚠️ estimativa)                                          |
| Escalas finas (0,2 s), qualquer disco                  | CPU (6× de overhead, cerca de 12 a 15 h)  | **o maior ganho**: milhares de janelas pequenas numa só STFT em lote. **Cerca de 2 a 3 h** (⚠️ estimativa) |
| Espectrograma de um arquivo na UI (`spectrogram_plot`) | STFT de um arquivo longo                  | menor latência interativa, útil na UI                                                                      |

### GPU-05 · API e comportamento

- **Parâmetros** de `compute(...)`, do `SpectrogramConfig` e do job runner:
  - `device="auto" | "cpu" | "cuda" | "cuda:1" | "mps" | "xpu"`, seguindo a
    convenção do PyTorch; ROCm aparece como `"cuda"` no PyTorch;
  - `backend="auto" | "numpy" | "cupy" | "torch" | "jax"`.
- **Resolução do `"auto"`:**
  1. detecta os backends instalados e os dispositivos disponíveis;
  2. prefere CuPy em NVIDIA e PyTorch nos demais;
  3. roda um teste rápido (calibração) e compara o resultado com o da CPU;
  4. se algo falhar, **cai para a CPU com um aviso. Nunca falha por ausência de
     GPU.**
- O dispositivo, o backend, a versão e o dtype ficam registrados na proveniência
  do store (`UX-17`). Resultados de CPU e de GPU precisam ser comparáveis dentro
  da tolerância documentada.
- `maui.gpu_info()` lista os backends e dispositivos detectados, com o motivo
  quando um deles não for usado. Serve para diagnóstico e para a UI.
- **Status de validação (decidido):**
  - cada par backend/dispositivo tem um status no código: `validated` ou
    `not_validated`;
  - no início, só CUDA (CuPy e PyTorch) pode chegar a `validated`, e só depois
    dos testes `gpu` passarem nesta máquina. ROCm, MPS e XPU começam como
    `not_validated`;
  - o `gpu_info()` mostra o status;
  - o primeiro uso de um par `not_validated` emite um `MauiWarning` informativo
    ("backend torch/mps não validado pelos mantenedores; o resultado foi
    conferido contra a CPU na calibração"), sem impedir o uso;
  - o status vai para a proveniência do store;
  - a documentação traz a mesma tabela, que é atualizada quando alguém valida um
    ambiente.

### GPU-06 · Empacotamento

- **Nada de GPU no core.** Extras:
  - `maui-software[gpu-cuda12]` e `[gpu-cuda13]`: CuPy para NVIDIA, direto do
    PyPI;
  - PyTorch: **sem extra**, com um guia de instalação. O wheel do PyPI só tem
    GPU no Linux com NVIDIA e no macOS (MPS); ROCm, XPU e CUDA no Windows vêm do
    índice do próprio PyTorch (⚠️ conferir na implementação). O maui detecta o
    torch se estiver presente.
- **Executável da UI:** o bundle padrão é só CPU, porque as bibliotecas de GPU
  acrescentam GBs e variam por fabricante. A GPU fica disponível:
  - quando a UI usa um ambiente Python do usuário com o backend instalado (o job
    runner da CLI, `ARQ-12`);
  - num deploy em servidor com GPU.

### GPU-07 · Testes e CI

- Os runners do GitHub não têm GPU.
  - O caminho em Array API roda na CI normal com `numpy` e com
    `array-api-strict`, e opcionalmente com o `torch` de CPU, que exercita o
    shim do torch sem GPU.
  - Os testes de GPU recebem o marcador `gpu` e rodam nesta máquina (NVIDIA) ou
    num runner self-hosted.
  - **AMD, Apple e Intel** ficam **"não validado"** (decidido) até alguém com
    esse hardware rodar `pytest -m gpu` e mandar o relatório de
    `maui.gpu_info()`. Só então o status muda no código e na documentação. A
    calibração do `device="auto"` (comparação com a CPU) continua protegendo o
    resultado nesses ambientes.
- Testes de equivalência entre CPU e GPU usam tolerância, e um benchmark GPU
  contra CPU entra no `TEST-09`.

## 6. Sequência sugerida

1. Antes de tudo, `ARQ-02`, `ARQ-03` e `ARQ-07`: janelamento, motor e presets
   com uma STFT única. Isso já dá cerca de 2× na CPU, eliminando a STFT
   duplicada.
2. **GPU-B em Array API desde o início:**
   - o shim (`GPU-01`), `device`/`backend="auto"` e `gpu_info()`;
   - validação em numpy, `array-api-strict` e CuPy (NVIDIA, nesta máquina) e no
     torch de CPU;
   - o extra `[gpu-cuda*]`.
3. **Publicar a tabela de status de validação** (`GPU-05`), com NVIDIA validada
   e o resto como "não validado". Promover MPS, ROCm e XPU conforme surgirem
   validações em hardware real.
4. Medir. Se o gargalo passar a ser os índices do maad, migrar os índices dos
   presets para Array API (GPU-A), um por vez, cada um com teste de
   equivalência.
