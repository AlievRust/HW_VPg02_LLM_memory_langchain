"""Самый простой агент LangChain, работающий через YandexGPT.

В этом примере показана базовая цепочка взаимодействия:

1. LangChain получает от модели описание нужного действия.
2. Агент вызывает обычную Python-функцию, оформленную как ``@tool``.
3. Результат функции возвращается модели.
4. Модель формирует финальный ответ пользователю.

Для вызова инструментов используется OpenAI-совместимый API Yandex AI Studio.
Это важно: адаптер ``sdk.models.completions(...).langchain()`` из Yandex SDK
подходит для обычного чата, но в текущей версии не реализует ``bind_tools``,
который требуется современному ``create_agent`` из LangChain.
"""

import os
from typing import Final

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# 1. Конфигурация и секреты
# ---------------------------------------------------------------------------

load_dotenv()

folder_id = os.getenv("YANDEX_FOLDER_ID")
api_key = os.getenv("YANDEX_API_KEY")

if not folder_id or not api_key:
    raise ValueError(
        "Не найдены YANDEX_FOLDER_ID и/или YANDEX_API_KEY. "
        "Добавьте их в файл .env."
    )


# ---------------------------------------------------------------------------
# 2. Подключение YandexGPT как ChatModel LangChain
# ---------------------------------------------------------------------------
#
# У Yandex AI Studio есть OpenAI-совместимый REST API. Поэтому мы используем
# стандартный адаптер LangChain ChatOpenAI, меняя только адрес API и имя
# модели. Для Yandex имя модели передаётся в виде URI:
#
#     gpt://<folder_id>/<model_name>
#
# Например: gpt://b1.../aliceai-llm.
# Если в .env уже указать полный URI gpt://..., код не будет добавлять
# folder_id второй раз.
base_url: Final[str] = os.getenv(
    "YANDEX_OPENAI_BASE_URL", "https://ai.api.cloud.yandex.net/v1"
).strip()
model_name = os.getenv("YANDEX_CLOUD_MODEL", "aliceai-llm").strip()

model_uri = (
    model_name
    if model_name.startswith("gpt://")
    else f"gpt://{folder_id}/{model_name}"
)

llm = ChatOpenAI(
    model=model_uri,
    api_key=api_key,
    base_url=base_url,
    # Нулевая температура делает учебный пример более предсказуемым:
    # модель реже меняет формулировку и надёжнее выбирает инструменты.
    temperature=0,
)


# ---------------------------------------------------------------------------
# 3. Инструменты агента
# ---------------------------------------------------------------------------
#
# Декоратор @tool превращает функцию в объект LangChain Tool. При этом
# LangChain автоматически строит JSON-схему аргументов по аннотациям типов.
# Docstring особенно важен: именно его описание видит модель и по нему
# решает, когда вызывать инструмент.
@tool
def count_words(text: str) -> str:
    """Посчитать количество слов в переданном тексте.

    Args:
        text: Произвольный текст, в котором нужно посчитать слова.

    Returns:
        Строка с количеством найденных слов.
    """
    words = text.split()
    return f"В тексте {len(words)} слов(а)."


@tool
def add_numbers(first: float, second: float) -> str:
    """Сложить два числа.

    Args:
        first: Первое слагаемое.
        second: Второе слагаемое.

    Returns:
        Строка с результатом сложения.
    """
    return f"Сумма: {first + second}."


# Список инструментов передаётся агенту. Агент не исполняет произвольный
# Python-код: он может вызвать только функции из этого списка.
tools = [count_words, add_numbers]


# ---------------------------------------------------------------------------
# 4. Создание агента
# ---------------------------------------------------------------------------
#
# create_agent в LangChain 1.x заменяет старую связку
# create_react_agent + AgentExecutor. Вызов агента ниже возвращает историю
# сообщений в поле result["messages"].
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "Ты полезный ассистент. Отвечай по-русски. "
        "Если вопрос требует подсчёта слов или сложения чисел, "
        "обязательно используй соответствующий инструмент."
    ),
)


# ---------------------------------------------------------------------------
# 5. Запуск примера
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    user_query = (
        "Посчитай слова в предложении: "
        "'Это простой агент на LangChain и YandexGPT.' "
        "А затем сложи 17 и 25. Ответ должен быть в стиле мастера Йоды"
    )

    # В LangChain 1.x вход агента имеет формат messages. После ответа модели
    # агент сам добавляет в историю сообщения о вызове tool и его результате.
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_query}]}
    )

    print(f"\n--- Вопрос пользователя ---\n{user_query}\n")
    
    # Печатаем факты вызова инструментов, чтобы было видно,
    # что ответ не просто сгенерирован моделью, а функции действительно
    # выполнялись.
        
    print("--- Вызовы инструментов ---")
    for message in result["messages"]:
        if getattr(message, "type", None) == "tool":
            print(f"{message.name}: {message.content}")

    print("\n--- Финальный ответ агента ---")
    print(result["messages"][-1].content)

    # для изучения структуры сырого ответа ИИ 
    #print(result)
