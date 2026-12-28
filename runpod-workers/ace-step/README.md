# ACE-Step — RunPod Serverless Worker

Генерация музыки для Music Agent. Контракт согласован с `MusicProvider`
(`src/musicgen/types.ts`): промпт/длительность/инструментальность → WAV-байты.

## Модель

| Параметр | Значение |
|---|---|
| Репозиторий | `ACE-Step/ACE-Step-v1-3.5B` (HF) + `github.com/ACE-Step/ACE-Step` |
| Лицензия | **Apache-2.0** |
| Параметры / размер | 3.5B, репозиторий ≈ 8.3 ГБ (диффузия + DCAE + вокодер + umt5-base) |
| Выход | WAV 48 кГц (внутренний латент 44.1 кГц), нормализуется в PCM16 |
| GPU | RTX 4090 24 ГБ (в README модели заявлен пик 8 ГБ после оптимизаций памяти) |
| Скорость | RTF 15.6× (60 шагов) / 34.5× (27 шагов) на RTX 4090 |

Реальный API (из `acestep/pipeline_ace_step.py`):

```python
from acestep.pipeline_ace_step import ACEStepPipeline
pipe = ACEStepPipeline(checkpoint_dir="/app/checkpoints", device_id=0, dtype="bfloat16",
                       torch_compile=False, cpu_offload=False, quantized=False,
                       overlapped_decode=False)
paths = pipe(format="wav", audio_duration=60.0, prompt="...", lyrics="",
             infer_step=60, guidance_scale=15.0, scheduler_type="euler",
             cfg_type="apg", omega_scale=10.0, manual_seeds=[42],
             save_path="/tmp/out.wav")   # → список путей к wav
```

`checkpoint_dir` обязан содержать `music_dcae_f8c8`, `music_vocoder`,
`ace_step_transformer`, `umt5-base` — ровно layout HF-репозитория модели
(Worker проверяет это при загрузке и падает с `model_load_failed`).

## Контракт задачи

| Поле | Тип | По умолчанию | Примечание |
|---|---|---|---|
| `prompt` | string | — | теги/жанр/настроение ≤ 1000 символов |
| `lyrics` | string | `""` | ≤ 4000; игнорируется при `instrumental=true` |
| `instrumental` | bool | `true` | |
| `duration_seconds` | float | 60 | 5…240 |
| `infer_step` | int | 60 | 8…120 |
| `guidance_scale` | float | 15.0 | 1.0…30.0 |
| `seed` | int | — | попадает в `manual_seeds` |
| `model` | string | — | при несовпадении → `model_mismatch` |

Выход: `artifact_base64`/`artifact_url`, `format="wav"`, `mime="audio/wav"`,
`bytes`, `sample_rate`, `channels`, `duration_seconds`, `bits` (из заголовка WAV),
`seed`, `model`, `generation_seconds`, `request_id`.

## Node-адаптер (G9.80)

Node-сторона уже подключена: `src/musicgen/ace-step-runpod.provider.ts`
(`MUSIC_AGENT_PROVIDER=ace-step`). Адаптер проверяет тариф и жёсткий лимит расходов
до вызова, принимает `artifact_base64` или `artifact_url`, проверяет WAV по заголовку
и сверяет объявленные метаданные worker'а с файлом.

Переменные приложения:

```dotenv
RUNPOD_MUSIC_ENDPOINT_ID=<endpoint id>
MUSIC_AGENT_ENABLED=true
MUSIC_AGENT_PROVIDER=ace-step
MUSIC_AGENT_MODEL=ACE-Step/ACE-Step-v1-3.5B   # должен совпадать с config/models.json
MUSIC_AGENT_PRICE_PER_AUDIO_MINUTE_USD=0.02   # 0 → запуск запрещён
MUSIC_AGENT_RUN_BUDGET_USD=1.00
```

Рекомендация: обновить worker до **ACE-Step 1.5** (MIT, <4 ГБ VRAM, <10 с на трек,
до 10 минут аудио). Тогда `config/models.json` и `MUSIC_AGENT_MODEL` меняются вместе.

## Защита расходов

- `duration_seconds` ≤ 240 и `infer_step` ≤ 120 — потолок работы на задачу.
- `WORKER_MAX_JOB_SECONDS` (300 с) проверяется до старта пайплайна; жёсткий предел —
  Execution Timeout эндпоинта (300–600 с).
- Отмена задачи со стороны приложения (`RunPodClient.cancelJob`) прекращает
  выполнение и тарификацию.

## Переменные окружения

`WORKER_BACKEND` (`ace-step`/`mock`), `ALLOW_MOCK_BACKEND`, `WORKER_CHECKPOINT_DIR`,
`WORKER_DTYPE`, `WORKER_DEVICE_ID`, `WORKER_TORCH_COMPILE`, `WORKER_CPU_OFFLOAD`,
`WORKER_QUANTIZED`, `WORKER_OVERLAPPED_DECODE`, `WORKER_DEFAULT_DURATION`,
`WORKER_DEFAULT_STEPS`, `WORKER_DEFAULT_GUIDANCE`, `WORKER_MAX_DURATION`,
`WORKER_MAX_JOB_SECONDS`, `WORKER_OUTPUT_MODE`, `WORKER_ARTIFACT_URL_BASE`.

## Сборка и тесты

```bash
cd runpod-workers
docker build -f ace-step/Dockerfile -t <registry>/ace-step-worker:1.0.0 .
# воспроизводимо: --build-arg ACE_STEP_REF=<commit-sha>; без весов в образе: --build-arg PRELOAD_MODEL=0
cd ace-step && python3 -m unittest discover -s tests -v      # 13 тестов без GPU
```

`torch/torchaudio/torchvision` не переустанавливаются: ACE-Step ставится с
`--no-deps`, иначе pip заменит CUDA-сборку базового образа версией из PyPI.

## Ограничения

- Сборка образа и GPU-прогон не выполнялись (нет Docker/GPU в среде подготовки).
- Версия исходников ACE-Step фиксируется только `ACE_STEP_REF` (по умолчанию `main`);
  перед production-сборкой нужно зафиксировать commit.
- Качество вокала и редких инструментов ограничено (см. раздел Limitations карточки модели);
  для инструментальных подложек это приемлемо.
