# Окружение CLIP Lab для Windows

**Состояние на 16 декабря 2026 года.** Проверена Э1.1 на ноутбуке. Инструкция устанавливает только программную среду. Она не загружает модель, процессор CLIP или датасеты. Для интеграции предусмотрена отдельная [задача Э1.2](roadmap.md#э1-подготовить-воспроизводимую-среду).

## Платформы по D09

Сведения предоставлены пользователем. Обе машины предназначены для разработки и предварительных проверок. Итоговые эксперименты и сравнительные измерения выполняются на стационарном ПК.

| Характеристика | Стационарный ПК | Ноутбук |
|---|---|---|
| ОС | Windows 11 | Windows 11 |
| CPU | AMD Ryzen 5 9600X | AMD Ryzen 9 8945HX |
| GPU | NVIDIA GeForce RTX 4080 SUPER | NVIDIA GeForce RTX 5070 Ti Laptop |
| Архитектура и Compute Capability | Ada Lovelace, 8.9 | Blackwell, 12.0 |
| VRAM | 16 ГБ | 12 ГБ |
| RAM | 64 ГБ | 32 ГБ |
| Свободно на диске | Около 200 ГБ | Около 350 ГБ |
| CUDA со слов пользователя | Доступна | Доступна |

### Что измерено на ноутбуке

До установки Windows сообщила версию 11 Домашняя 10.0.26300 x64, Ryzen 9 8945HX, около 31,2 ГиБ доступной системе физической памяти и 364,1 ГиБ свободного места на диске проекта. Свободное место меняется. Git 2.53.0.windows.2, PowerShell 7.7.0, есть `tar.exe` и `nvidia-smi`. Команды `py`, `pip`, `nvcc` не обнаружены в PATH. Для `python` и `python3` обнаружены псевдонимы WindowsApps. Рабочий системный интерпретатор в проверенных местах не найден.

По `nvidia-smi` обнаружена одна RTX 5070 Ti Laptop GPU, 12 227 МиБ VRAM, Compute Capability 12.0, WDDM, драйвер 610.88. Поле CUDA UMD 13.3 относится к драйверу. В установленном PyTorch и в его DLL по [cudaRuntimeGetVersion](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART____VERSION.html) получено 12.8. Отдельный CUDA Toolkit для этих проверок не понадобился.

### Что ещё проверить

На ПК все характеристики пока даны пользователем. Сверить версию ОС, CPU, память, диск, драйвер, GPU, Compute Capability и работоспособность всего окружения по инструкции ниже. На обеих машинах пока не измерены потребление памяти CLIP, реальная загрузка данных и производительность. Ограничения времени, сети и памяти сверх характеристик машин неизвестны. Облачный GPU не требуется.

**Расчёт для BloodMNIST.** По [описанию данных](research_methodology.md#2-данные-и-разбиения) массив из 17 092 RGB-изображений 224 × 224 при одном байте на канал занимает около 2,40 ГиБ. Один входной пакет из 32 изображений FP32 занимает 18,375 МиБ. Эти значения не включают архив, дополнительные копии, параметры модели, активации и рабочие буферы. Есть основания сохранить выбранное разрешение. Фактический пик и достаточность ресурсов для полной обработки остаются открытыми.

## Выбор версий

Целевая среда — CPython 3.12.16 x64, pip 26.3.1, Windows 11. Версия 3.12 соответствует заданию и поддерживается всеми выбранными пакетами. Для неё доступны готовые колёса без локальной компиляции. В отсутствие системного Python использована [переносимая сборка Astral](https://github.com/astral-sh/python-build-standalone/blob/main/README.md) и стандартный [venv](https://docs.python.org/3.12/library/venv.html). Системные программы, PATH и драйверы не менялись.

| Пакет | Версия | Назначение |
|---|---|---|
| torch | 2.11.0+cu128 | Тензоры, CPU и CUDA |
| torchvision | 0.26.0+cu128 | Операции с изображениями, совместимая пара с torch |
| transformers | 5.27.1 | Интерфейсы модели и процессора CLIP |
| Pillow | 13.0.0 | Чтение и преобразование изображений |
| numpy | 2.5.5 | Векторы и матрицы |
| pandas | 3.1.2 | Таблицы данных и результатов |
| scikit-learn | 1.10.0 | Разбиения, Linear Probe, метрики |
| medmnist | 3.0.2 | Доступ к BloodMNIST на этапе подготовки данных |
| matplotlib | 3.11.2 | Графики |
| seaborn | 0.13.2 | Визуализация распределений и матриц ошибок |
| streamlit | 1.68.0 | Локальная демонстрация |
| pytest | 9.2.0 | Автоматические тесты |
| ruff | 0.17.7 | Статическая проверка и форматирование |

Пара torch и torchvision опубликована в [таблице PyTorch для Windows](https://pytorch.org/get-started/previous-versions/). Выбрана стабильная сборка CUDA 12.8 с [поддержкой Blackwell](https://pytorch.org/blog/pytorch-2.7/). Полученный список архитектур — `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120`. Для Blackwell 12.0 есть `sm_120`. Отдельной цели `sm_89` нет. Согласно [руководству NVIDIA для Ada](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html), двоичный код 8.6 совместим с 8.9. Это обоснование для ПК до локальной проверки.

Остальные прямые зависимости выбраны из стабильных выпусков PyPI для Python 3.12 с учётом [требований Transformers](https://huggingface.co/docs/transformers/installation) и [MedMNIST](https://pypi.org/project/medmnist/3.0.2/). Проверены разрешение зависимостей pip, импорты и версии. Функции будущего приложения ещё не проверялись.

## Установка на втором компьютере

В PowerShell откройте корень клона с файлами Э1.1. Для повторения используйте ту же ревизию проекта, что и на ноутбуке. В исходном `e2c497d` этих файлов ещё нет. Для загрузки нужны GitHub, PyPI и сервер колёс PyTorch. Потребуется место под архивы, кэш pip и распакованные файлы. Только колесо torch занимает примерно 2,75 ГБ.

Выполняйте каждый блок целиком. При ошибке остановитесь и устраните её перед следующим шагом. Для уже настроенной среды пропустите создание окружения и установку пакетов. Выполните проверку версии pip, `pip check` и шаг 3.

```powershell
$ErrorActionPreference = 'Stop'
git status --short --branch
if ($LASTEXITCODE -ne 0) { throw 'Не удалось проверить состояние Git' }
git rev-parse --short HEAD
if ($LASTEXITCODE -ne 0) { throw 'Не удалось определить коммит HEAD' }
Get-CimInstance Win32_Processor | Select-Object Name
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-PSDrive -PSProvider FileSystem
nvidia-smi
if ($LASTEXITCODE -ne 0) { throw 'Ошибка nvidia-smi. Проверьте драйвер NVIDIA' }
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
if ($LASTEXITCODE -ne 0) { throw 'Не удалось получить характеристики GPU' }
```

### 1. Создать локальное окружение

Для точного повтора на обеих машинах используйте в новом клоне [релиз Astral от 15 декабря](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215). SHA-256 всего архива проверяется до распаковки. В архив входит колесо `pip-26.3.1-py3-none-any.whl`. При создании `.venv` модуль `venv` использует его через `ensurepip`. Отдельная загрузка pip не нужна. Не копируйте готовую `.venv` между машинами. Каталог `.python` с базовым интерпретатором нужен для работы этой `.venv`.

```powershell
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory .python | Out-Null
$url = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz'
Invoke-WebRequest -Uri $url -OutFile .python/cpython.tar.gz
if ((Get-FileHash .python/cpython.tar.gz -Algorithm SHA256).Hash -ne 'b5bd28026facbca690b9bd546d98e638a1fa9351298de0896f0d31073c4e7a81') { throw 'SHA-256 не совпадает' }
tar.exe -xzf .python/cpython.tar.gz -C .python
if ($LASTEXITCODE -ne 0) { throw 'Ошибка распаковки CPython' }
.\.python\python\python.exe -I -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Ошибка создания .venv из переносимого CPython' }
```

Если через Python Launcher уже доступен CPython 3.12.16 x64, вместо блока выше можно выполнить следующий. При несовпадении версии встроенного pip используйте архив Astral.

```powershell
$ErrorActionPreference = 'Stop'
$bundledPip = py -3.12 -I -m ensurepip --version
if ($LASTEXITCODE -ne 0) { throw 'Не удалось проверить встроенный pip через Python Launcher' }
if ($bundledPip -ne 'pip 26.3.1') { throw "Обнаружен $bundledPip. Используйте архив Astral" }
py -3.12 -I -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Ошибка создания .venv через Python Launcher' }
```

Для обоих способов проверьте фактическую версию pip в `.venv` до установки зависимостей. Активация окружения не требуется.

```powershell
$ErrorActionPreference = 'Stop'
$pipVersion = & .\.venv\Scripts\python.exe -I -c "import pip; print(pip.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'Не удалось определить версию pip в .venv' }
if ($pipVersion -ne '26.3.1') { throw "В .venv найден pip $pipVersion. Требуется 26.3.1 из архива Astral" }
Write-Output "Версия pip в .venv подтверждена — $pipVersion"
```

### 2. Установить CUDA-сборки и остальные библиотеки

Одна команда устанавливает [полный список](../requirements.lock) с [проверкой хешей pip](https://pip.pypa.io/en/stable/topics/secure-installs/). В него включены [два колеса CUDA](../requirements-torch.txt) из официальных индексов [torch](https://download.pytorch.org/whl/cu128/torch/) и [torchvision](https://download.pytorch.org/whl/cu128/torchvision/), а также 88 пакетов PyPI. [Список прямых зависимостей PyPI](../requirements.in) служит для пересмотра версий. Установка только из него не воспроизводит CUDA-сборку.

```powershell
$ErrorActionPreference = 'Stop'
$python = '.\.venv\Scripts\python.exe'
& $python -I -m pip --isolated --require-virtualenv --disable-pip-version-check --cache-dir .cache/pip install --only-binary=:all: --timeout 120 --index-url https://pypi.org/simple --require-hashes -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw 'Ошибка установки зависимостей из requirements.lock' }
```

Проверьте совместимость установленных пакетов.

```powershell
$ErrorActionPreference = 'Stop'
.\.venv\Scripts\python.exe -I -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Проверка pip check не пройдена. См. сообщения выше' }
```

Ожидается `No broken requirements found.` Для проверки плана чистой установки без изменения пакетов можно добавить к команде установки `--dry-run --ignore-installed`. При подготовке списка на ноутбуке сначала установлены два CUDA-колеса, затем остальные пакеты с учётом зависимостей этой пары. Версии и SHA-256 взяты из отчётов pip. Повторное разрешение по полному списку с игнорированием установленных пакетов совпало по всем 90 позициям. Установка в чистом клоне на ПК ещё предстоит.

### 3. Проверить CPU, CUDA и тесты

```powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$python = '.\.venv\Scripts\python.exe'
& $python scripts/check_environment.py --device cuda --batch-size 32
if ($LASTEXITCODE -ne 0) { throw 'Не пройдена диагностика CUDA' }
& $python scripts/check_environment.py --device cpu --batch-size 1
if ($LASTEXITCODE -ne 0) { throw 'Не пройдена диагностика CPU' }
& $python scripts/check_environment.py --device auto
if ($LASTEXITCODE -ne 0) { throw 'Не пройдена диагностика в режиме auto' }
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Pytest завершился с ошибкой' }
& $python -m ruff check scripts tests
if ($LASTEXITCODE -ne 0) { throw 'Ruff обнаружил ошибки при проверке кода' }
& $python -m ruff format --check scripts tests
if ($LASTEXITCODE -ne 0) { throw 'Ruff не подтвердил форматирование кода' }
```

[Диагностика](../scripts/check_environment.py) проверяет CPU во всех режимах. В режиме `cuda` она дополнительно проверяет каждое видимое устройство и возвращает ошибку при отсутствии CUDA. Режим `auto` сообщает о выборе CPU при отсутствии видимого GPU. При сбое самой операции на GPU диагностика завершается с ошибкой. Режим `cpu` выводит сведения о CUDA без матричной операции на GPU. Параметр `--batch-size` принимает положительное целое, по умолчанию 32. Здесь он задаёт количество тестовых матриц.

На ПК ожидаются RTX 4080 SUPER, Compute Capability 8.9, CUDA Runtime 12.8 и верный результат на CPU и CUDA. Сохраните сведения об ОС, драйвере, ревизии проекта и выходе проверок для сверки с ноутбуком. Пропуск GPU-теста при недоступности CUDA оставляет проверку GPU незавершённой.

### Проверено на ноутбуке 16 декабря 2026 года

- Все 13 прямых пакетов импортируются. Дополнительно в автономном режиме импортированы классы `CLIPModel` и `CLIPProcessor` без создания экземпляров и обращения к весам.
- На CPU и `cuda:0` все 32 произведения совпали с эталоном `[[13, -2], [4, -3]]`. После GPU-операции выполнена синхронизация. Отдельно проверены CPU с пакетом 1 и автоматический выбор GPU с пакетом 2.
- При скрытом через `CUDA_VISIBLE_DEVICES=-1` устройстве режим `auto` выбрал CPU, а явный `cuda` выдал диагностическое сообщение и код 1.
- `pip check` не обнаружил конфликтов. [Тесты](../tests/test_environment.py) прошли без пропусков. Ruff подтвердил отсутствие замечаний и соответствие формату.

## Точность и условия замеров

Предварительный порядок по [D09](decisions.md) сохраняет [научный протокол](research_methodology.md). Точные допуски для CLIP и параметры замеров предстоит согласовать до завершения Э1.

1. Базовый режим FP32 без автосмешивания типов. В диагностике заданы `torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision` и `torch.backends.cudnn.fp32_precision` равными `"ieee"` по [документации PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html). TF32 отключён. Проверить внешние переопределения TF32 и записать фактические настройки. Переход на FP16 допускается только после проверки корректности относительно FP32.
2. Для малых целочисленных значений теста умножения применяются нулевые абсолютный и относительный допуски. Для модели отдельно согласовать абсолютный и относительный допуски, сравнивать одинаковые входы и порядок, фиксировать ревизию, обработку, режим оценки, типы, размер пакета, отклонения и изменения ранжирования. Проверки проводить вне test.
3. Итоговые замеры выполнять на стационарном ПК. Фиксировать версии ПО, драйвер, устройство, режим питания, фоновую нагрузку, состояние кэша, прогрев, число повторов и границы измеряемой операции. Синхронизировать CUDA до начала и после конца замера. Сбрасывать статистику пика видеопамяти перед измерением, различать занятую и зарезервированную память, отдельно учитывать RAM.
4. Раздельно измерять подготовку галереи, запрос к готовой галерее, обучение и применение классификатора. Не объединять результаты двух машин в одно сравнение. Проверка матриц не определяет производительность CLIP или допустимый пакет изображений. Технический пилот E0 запланирован на Э3.

## Диагностика проблем

| Симптом | Действие |
|---|---|
| `python` ведёт в WindowsApps или `py` отсутствует | Использовать переносимый CPython из шага 1 и путь к интерпретатору в `.venv` |
| pip сообщает о неподходящем колесе | Сверить CPython 3.12, x64, Windows и `-m pip --version`. Файл фиксации рассчитан на эту платформу |
| Ошибка хеша или загрузки | Проверить доступ к источнику и повторить с чистым кэшем. При несовпадении SHA-256 остановить установку и сверить источник |
| CUDA недоступна, ошибка DLL или ядра GPU | Сверить `nvidia-smi`, видимость GPU, драйвер, версии с суффиксом `+cu128` и список архитектур. Выполнить диагностику с явным `--device cuda`. Изменения драйверов и системных компонентов согласовать отдельно |
| Предупреждение MedMNIST о каталоге | Проверить доступ на запись в `.cache`. На время импорта диагностика направляет создаваемый библиотекой каталог в `.cache/.medmnist` и восстанавливает переменную профиля |
| Недостаточно памяти | Уменьшить диагностический пакет через `--batch-size` и указать его в отчёте. Изменения поставки данных требуют согласования |
