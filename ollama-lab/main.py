"""
Генератор отчёта для инференса LLM через Ollama.

Создаёт:
- отчёт в формате Markdown
- отчёт в формате CSV
"""

from datetime import datetime
import json
import requests
import csv
import os

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:0.5b"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

json_log = []

def query_llm(prompt: str) -> str:
    """
    Отправляет запрос (prompt) на сервер Ollama.

    Args:
        prompt (str): входной вопрос

    Returns:
        str: ответ модели
    """
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json().get("response", "").strip()


def run_inference(prompts: list[str]) -> list[tuple[str, str]]:
    """
    Выполняет пакетный инференс и собирает логи.

    Returns:
        list[tuple[str, str]]: (запрос, ответ)
    """
    results = []

    for prompt in prompts:
        print(f"Processing: {prompt}")

        answer = query_llm(prompt)

        results.append((prompt, answer))

        # логируем каждый запрос
        json_log.append({
            "prompt": prompt,
            "response": answer,
            "model": MODEL,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })

    return results


def save_csv(results, filename="report.csv"):
    """
    Сохраняет результаты инференса в CSV файл с разделителем ';'.

    Args:
        results (list[tuple[str, str]]): пары (запрос, ответ)
        filename (str): имя выходного файла
    """
    path = os.path.join(REPORTS_DIR, filename)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=';')

        writer.writerow(["prompt", "response"])

        for prompt, response in results:
            # убираем переносы строк, чтобы не ломали CSV
            response = response.replace("\n", " ")
            writer.writerow([prompt, response])


def save_markdown(results, filename="report.md"):
    """
    Сохраняет результаты в Markdown-отчёт.
    """
    path = os.path.join(REPORTS_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write("# LLM Inference Report\n\n")
        f.write("| Prompt | Response |\n")
        f.write("|--------|----------|\n")

        for p, r in results:
            r = r.replace("\n", " ")
            f.write(f"| {p} | {r} |\n")


def save_json_log(filename="log.json"):
    """
    Сохраняет полный лог инференса в JSON файл.

    Args:
        filename (str): имя выходного файла
    """
    path = os.path.join(REPORTS_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_log, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":

    prompts = [
        "Что такое Docker?",
        "Объясни HTTP простыми словами",
        "Что такое база данных?",
        "Разница TCP и UDP",
        "Что такое API?",
        "Что такое JSON?",
        "Что такое Linux?",
        "Как работает DNS?",
        "Что такое машинное обучение?",
        "Что такое REST API?"
    ]

    results = run_inference(prompts)

    save_csv(results)
    save_markdown(results)
    save_json_log()

    print("\nDone! Reports saved in /reports")