# YOLOX em Rust

Implementação integralmente Rust de inferência YOLOX com Burn. Os presets usam os checkpoints
COCO oficiais que originam os modelos convertidos do projeto `../yolox-ncnn` e reproduzem seu
pré/pós-processamento: letterbox superior-esquerdo preenchido com 114, strides 8/16/32,
score 0,25 e NMS global 0,45.

Os arquivos NCNN `.param`/`.bin` não são carregados: eles são uma representação de grafo própria
do runtime NCNN. Os valores treinados equivalentes são importados diretamente dos checkpoints
PyTorch oficiais e toda a inferência permanece em Rust.

## Executar

O mesmo binário contém os backends Flex, CPU/CubeCL, WGPU e NdArray. Em ARM64, o padrão é Flex,
FP32 e quatro threads; nas demais arquiteturas, o padrão é WGPU.

Configuração recomendada para TV box ARM64:

```bash
cargo run --release -- dog_bike_man.jpg \
  --backend flex --threads 4 --precision f32 \
  --warmup 5 --runs 20 --profile
```

Se o projeto for compilado diretamente na própria TV box Linux, habilite otimizações específicas
do processador:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Não use `target-cpu=native` ao fazer cross-compilation em uma máquina x86, pois nesse caso
`native` se refere ao computador que está compilando, não à TV box.

GPU via WGPU:

```bash
cargo run --release -- dog_bike_man.jpg --backend wgpu -w nano -o output.jpg
```

CPU com NdArray, SIMD e quatro threads:

```bash
cargo run --release -- dog_bike_man.jpg \
  --backend ndarray --threads 4 -w nano -o output.jpg
```

CPU com Flex, que possui caminhos diretos para convoluções depthwise e 1×1 e SIMD NEON:

```bash
cargo run --release -- dog_bike_man.jpg \
  --backend flex --threads 4 -w nano -o output.jpg
```

Não é necessário recompilar nem selecionar features para trocar o backend.

CPU CubeCL/LLVM experimental (faz JIT; use pelo menos cinco warmups):

```bash
cargo run --release -- dog_bike_man.jpg \
  --backend cpu --precision f32 --warmup 5 --runs 20 --profile
```

Presets e tamanhos padrão iguais aos do projeto NCNN:

- `nano` / `n`: 416
- `tiny` / `t`: 416
- `small` / `s`: 640

Para medir várias inferências depois de aquecer o backend:

```bash
cargo run --release -- dog_bike_man.jpg -w nano --warmup 2 --runs 10
```

Opções disponíveis:

```text
-i, --image <path>       imagem de entrada (também aceita como primeiro argumento)
-o, --output <path>      saída; padrão: output.jpg
-w, --model <preset>     nano, tiny ou small; padrão: nano
--backend <backend>      cpu, flex, wgpu ou ndarray; ARM64 usa flex por padrão
-j, --threads <n>        quantidade de threads de CPU
--precision <tipo>       f32 (padrão) ou f16; ndarray suporta apenas f32
--profile                mostra tempo médio de cada estágio do pipeline
-s, --size <pixels>      sobrescreve o tamanho, que deve ser múltiplo de 32
--score <float>           limiar de confiança; padrão: 0.25
--iou <float>             limiar de NMS; padrão: 0.45
--warmup <n>              execuções de aquecimento
--runs <n>                execuções medidas
```

`--threads` configura o pool usado pelos backends Flex/NdArray e demais tarefas CPU. No backend WGPU,
a paralelização dos shaders é decidida pela GPU. No backend CPU/CubeCL 0.21, a quantidade de
workers JIT é obtida do sistema operacional e não pode ser limitada diretamente por essa API.

FP16 deve ser medido no aparelho: ele pode ajudar em ARMv8.2+ com suporte FP16 nativo, mas fica
mais lento em processadores que precisam emular parte das operações.

O preprocessamento já produz diretamente o tensor Focus `[1, 12, 208, 208]`, evitando canvas
intermediário, permutação HWC→CHW e operações de slice/concat no backend.

Os pesos são baixados uma vez para `~/.cache/yolox-burn`. Para uma comparação válida com NCNN,
compile sempre com `--release`, use o mesmo preset/tamanho e descarte execuções de aquecimento.
O primeiro build release pode demorar por causa do LTO; builds seguintes reutilizam o cache.
Cada `run` mede o mesmo escopo de `YoloX::detect` do NCNN: letterbox, conversão/upload,
rede, sincronização/cópia para CPU, decode e NMS. Leitura da imagem e desenho ficam fora.
