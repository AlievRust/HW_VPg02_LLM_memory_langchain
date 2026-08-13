# LangChain + YandexGPT: простой агент

Учебный пример минимального агента на LangChain, подключённого к YandexGPT через OpenAI-совместимый API Yandex AI Studio.

Агент умеет вызывать два инструмента:

- `count_words` — считает слова в тексте;
- `add_numbers` — складывает два числа.

## Установка

Активируйте виртуальное окружение и установите зависимости:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Настройка

Создайте файл `.env` рядом с `main.py` на основе `.env.example`:

```env
YANDEX_FOLDER_ID="идентификатор_каталога"
YANDEX_API_KEY="API_ключ"
YANDEX_CLOUD_MODEL="aliceai-llm"
YANDEX_OPENAI_BASE_URL="https://ai.api.cloud.yandex.net/v1"
```

API-ключ не следует публиковать или добавлять в Git.

## Запуск

```powershell
python main.py
```

В консоли будут показаны вызовы инструментов и финальный ответ агента.

## Как это устроено

`ChatOpenAI` используется как совместимый клиент для YandexGPT, `@tool` превращает Python-функции в инструменты LangChain, а `create_agent` управляет циклом: модель выбирает tool, получает результат и формирует ответ.
