# Tolstoy-RNN: Character-level Language Model

Проект по deep learning, в котором реализована и обучена рекуррентная нейронная сеть _(RNN/LSTM/GRU)_ для генерации текста в стиле Льва Толстого. Все написано с нуля с использованием PyTorch.

## Краткое описание

Реализован полный цикл (end-to-end pipeline) обучения посимвольной языковой модели (Character-level Language Model). Вместо предсказания слов модель предсказывает следующий символ в последовательности. Несмотря на простоту, такой подход все же позволяет выучить грамматику, пунктуацию и стилистические паттерны Толстого из сырого текста.

### Особенности

* **Гибкая архитектура**: поддержка стандартных архитектур RNN, GRU и многослойных LSTM через единый класс модели (паттерн `Dispatch Table`).
* **Train Loop**: есть отсечение градиентов (gradient clipping), есть кастомная инициализация весов (Orthogonal + Forget Gate Bias для LSTM), и, конечно, есть регуляризация Dropout.
* **Трекинг экспериментов**: интеграция с **Weights & Biases (W&B)** для мониторинга кривых обучения (Loss) и системных метрик в реальном времени.

## Быстрый старт

### 1. Установка

В проекте используется пакетный менеджер `uv` для быстрого управления зависимостями.

Однако если у вас его нет, можно установить через `pip` (нужен Python 3.11) - тогда далее вместо `uv run` используйте `python`.

```bash
# Клонирование репозитория
git clone https://github.com/financier-py/rnn-text-gen.git
cd rnn-text-gen

# Установка зависимостей через uv
uv sync

# Или через pip
pip install -r requirements.txt
```

### 2. Подготовка данных

Положите текст «Войны и мира» на английском в `data/raw/war_and_peace_en.txt` (папка `data/` в `.gitignore`, поэтому данных в репозитории нет) и создайте `data/processed/` - скрипт сам её не создаёт. Очищаем текст и генерируем словарь символов. Результат сохраняется в `data/processed/` $:)$

```bash
mkdir -p data/processed
uv run src/preprocess.py
```

### 3. Обучение модели

Тут вы можете настроить любые свои гиперпараметры в словаре `CONFIG` внутри самого скрипта. Для трекинга понадобится авторизация в W&B (`uv run wandb login`), либо можно запустить без него через `WANDB_MODE=disabled`.

```bash
uv run src/train.py
```

### 4. Генерация текста

После завершения обучения все веса сохраняются в `checkpoints/` (по умолчанию в `checkpoints/best_lstm.pth`). Вот они и будут использоваться далее для генерации как раз. Тут вы еще можете поиграться с температурой и с начальной фразой - параметры задаются прямо в `src/generate.py`.

Генерация:

```bash
uv run src/generate.py
```

## Архитектура модели

Мной были выбраны следующие слои:

1. **Embedding Layer**: преобразует индексы символов в плотные векторы.
2. **RNN/GRU/LSTM Layer**: тот самый рекуррентный слой, который и обрабатывает последовательности символов.
3. **Dropout Layer**: для регуляризации $:)$
4. **Linear Layer**: проецирует выход RNN обратно в пространство словаря, выдавая логиты!

## Пример работы

Начальная фраза была:

```text
prince andrew
```

Выдало:

```text
prince andrew. "why do you know it was all right?"

"yes, that's not such a thing."

"oh, you're sure that the count will imagined this to the name of the condition of the enemy's, the enthusiasm that presented the strength of the beloved body and dangerovs, went on."
```

## Стек технологий

* Python 3.11
* PyTorch
* Weights & Biases
* uv

## Какие-то графики с W&B

![График W&B](images/wandb-1.png)

![График W&B](images/wandb-2.png)

## Мои графики

![График из EDA](images/eda-1.png)

![График из EDA](images/eda-2.png)

![График из EDA](images/eda-3.png)
