"""База знань готелю у ChromaDB та RAG-інструмент search_knowledge.

У базі лише правила готелю; дані бронювань і ціни номерів повертають
інструменти з tools.py.

Запуск: python -m domain.knowledge
"""

import hashlib
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from domain.tools import fail, ok, validation_error

BASE_DIR = Path(__file__).parent.parent  # корінь проєкту
load_dotenv(BASE_DIR / ".env")  # ключ OpenAI для ембедингів

CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hotel_rules"
EMBEDDING_MODEL = "text-embedding-3-large"
TOP_K = 3  # скільки документів повертає пошук
MIN_QUERY_LENGTH = 3

# Кожен документ починається з назви теми і двокрапки
DOCUMENTS = [
    "Заселення і виселення: заселення з 14:00, виселення до 12:00. "
    "Для заселення потрібен паспорт або документ у застосунку Дія. "
    "Рецепція працює цілодобово, багаж можна безкоштовно залишити "
    "в камері зберігання.",
    "Ранній заїзд і пізній виїзд: ранній заїзд з 8:00 коштує 50% "
    "вартості однієї ночі, пізній виїзд до 18:00 - теж 50%, після 18:00 "
    "оплачується повна ніч. Послуга надається лише за наявності "
    "вільного номера, її треба узгодити з рецепцією заздалегідь.",
    "Скасування бронювання: за 3 і більше днів до заїзду скасування "
    "безкоштовне, повертається вся сума. За 1-2 дні до заїзду "
    "утримується вартість першої ночі. У день заїзду або якщо гість "
    "не приїхав, кошти не повертаються. Скасоване бронювання відновити "
    "неможливо. Гроші повертаються на картку протягом 5 банківських днів.",
    "Оплата: під час бронювання з картки одразу списується повна "
    "вартість проживання. Приймаються картки Visa і Mastercard. Готівкою "
    "можна оплатити лише додаткові послуги на рецепції. Туристичний "
    "збір уже входить у вартість.",
    "Діти: дитяче ліжечко для дітей до 3 років надається безкоштовно "
    "за попереднім запитом. Додаткове ліжко для дитини до 12 років "
    "коштує 400 грн за ніч і ставиться лише в номерах 'комфорт' і "
    "'люкс'. Дитяча кімната з вихователем працює з 10:00 до 19:00.",
    "Тварини: проживання з тваринами дозволене лише в номерах "
    "'стандарт' і 'комфорт'. Приймаються собаки та коти вагою до 10 кг, "
    "не більше однієї тварини на номер, доплата 300 грн за ніч. "
    "У ресторан і басейн із тваринами заходити не можна.",
    "Сніданок: шведський стіл у ресторані на першому поверсі з 7:00 "
    "до 10:30, у вихідні до 11:00. Якщо замовити сніданок разом із "
    "бронюванням, він коштує 350 грн за гостя за ніч, на місці - "
    "450 грн.",
    "Паркінг: підземний паркінг на 20 місць коштує 200 грн за добу, "
    "місце треба забронювати заздалегідь через рецепцію. Зарядка "
    "електромобіля - 100 грн за сесію. Наземна парковка біля готелю "
    "безкоштовна, але не охороняється.",
    "Куріння: у номерах і всіх приміщеннях готелю курити заборонено, "
    "зокрема електронні сигарети. Штраф за куріння в номері - 2000 грн. "
    "Місце для куріння є на терасі другого поверху.",
    "Знижки: при бронюванні від 7 ночей діє знижка 10% на всю вартість "
    "проживання. Постійним гостям, які мають п'ять і більше завершених "
    "бронювань, безкоштовно надається пізній виїзд до 14:00. Знижки "
    "не сумуються з акційними пропозиціями.",
    "Трансфер: трансфер з аеропорту або залізничного вокзалу коштує "
    "600 грн в один бік за авто до трьох пасажирів. Замовити його треба "
    "не пізніше ніж за 24 години до приїзду, водій зустрічає з табличкою.",
    "Типи номерів: 'стандарт' (22 кв. м) розрахований на 1-2 гостей, "
    "'комфорт' (30 кв. м) - до 3 гостей, 'люкс' (55 кв. м, дві кімнати) "
    "- до 4 гостей. У всіх номерах є Wi-Fi, кондиціонер, сейф і чайник, "
    "у люксі також кавомашина і ванна. Ціну й наявність номерів на "
    "конкретні дати показує система бронювання.",
]

_collection = None  # колекція відкривається під час першого пошуку


def documents_hash() -> str:
    """Відбиток списку документів: за ним видно, що база застаріла."""
    text = "\n".join(DOCUMENTS)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def make_embedding_function():
    """Ембединги OpenAI: стандартний ембедер ChromaDB слабкий в українській."""
    return OpenAIEmbeddingFunction(
        api_key_env_var="OPENAI_API_KEY",
        model_name=EMBEDDING_MODEL,
    )


def get_collection():
    """Відкриває колекцію ChromaDB і за потреби наповнює її документами."""
    global _collection
    if _collection is not None:
        return _collection

    settings = {
        "name": COLLECTION_NAME,
        "embedding_function": make_embedding_function(),
        "metadata": {"documents_hash": documents_hash()},
    }
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(**settings)
    if collection.metadata.get("documents_hash") != documents_hash():
        # у базі лежать старі документи
        client.delete_collection(COLLECTION_NAME)
        collection = client.create_collection(**settings)
    if collection.count() == 0:
        doc_ids = [f"doc_{i}" for i in range(len(DOCUMENTS))]
        collection.add(documents=DOCUMENTS, ids=doc_ids)
    _collection = collection
    return _collection


class SearchKnowledgeInput(BaseModel):
    """Параметри пошуку в базі знань."""

    query: str = Field(
        description=(
            "Пошуковий запит українською, напр. 'правила скасування бронювання'"
        )
    )

    @field_validator("query")
    @classmethod
    def query_is_not_empty(cls, v: str) -> str:
        """Перевіряє, що запит не порожній і не надто короткий."""
        v = v.strip()
        if len(v) < MIN_QUERY_LENGTH:
            raise ValueError(f"Запит має містити щонайменше {MIN_QUERY_LENGTH} символи")
        return v


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str) -> str:
    """Знайти в базі знань правила готелю і ціни додаткових послуг.

    Використовуй, коли потрібна довідкова інформація: час заселення
    і виселення, ранній заїзд і пізній виїзд, правила скасування,
    оплата, діти, тварини, сніданок, паркінг, куріння, знижки,
    трансфер, опис типів номерів.
    НЕ використовуй для даних про конкретне бронювання (це
    list_bookings і calculate_refund) і для ціни чи наявності номерів
    на дати (це check_availability).

    Args:
        query: Пошуковий запит українською, напр. 'чи можна з собакою'.

    Returns:
        JSON-рядок {"status": "success", "data": {...}} з полями query
        і documents (три найближчі за змістом документи).
        {"status": "error", "error": "..."}, якщо пошук не вдався.

    Приклад: search_knowledge(query='о котрій заселення')
    """
    try:
        results = get_collection().query(query_texts=[query], n_results=TOP_K)
    except Exception as error:
        # база знань недоступна: немає ключа, мережі або файлів бази
        return fail(f"Пошук у базі знань не вдався: {error}")
    return ok({"query": query, "documents": results["documents"][0]})


# некоректний запит не кидає виняток, а повертає JSON з помилкою
search_knowledge.handle_validation_error = validation_error


# Перевірочні запити: текст запиту і тема документа, який має знайтись
CHECK_QUERIES = [
    ("о котрій годині можна заселитися", "Заселення і виселення"),
    ("хочу виїхати ввечері, скільки це коштує", "Ранній заїзд"),
    ("що буде з грошима, якщо я не приїду", "Скасування"),
    ("чи можна заплатити готівкою", "Оплата"),
    ("чи є ліжечко для немовляти", "Діти"),
    ("чи можна приїхати з собакою", "Тварини"),
    ("до котрої години сніданок", "Сніданок"),
    ("де залишити машину", "Паркінг"),
    ("чи можна курити на балконі", "Куріння"),
    ("чи є знижка, якщо жити два тижні", "Знижки"),
    ("як дістатися з аеропорту", "Трансфер"),
    ("на скільки людей розрахований люкс", "Типи номерів"),
]


if __name__ == "__main__":
    print(f"База знань: документів у колекції - {get_collection().count()}")

    # Некоректний запит повертає помилку, а не виняток
    print(f"\n[QUERY] 'a'\n    -> {search_knowledge.invoke({'query': 'a'})}")

    # Для кожного запиту показую теми трьох знайдених документів
    first = 0
    for query, expected in CHECK_QUERIES:
        result = json.loads(search_knowledge.invoke({"query": query}))
        if result["status"] == "error":
            print(f"[ERROR] {query}\n    -> {result['error']}")
            continue
        topics = [doc.split(":")[0] for doc in result["data"]["documents"]]
        found = topics[0].startswith(expected)
        first += found
        print(f"[{'OK' if found else '--'}] {query}\n    -> {topics}")
    print(f"\nПотрібний документ перший у {first} з {len(CHECK_QUERIES)} запитів")
