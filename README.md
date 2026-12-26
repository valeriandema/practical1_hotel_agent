# Асистент гостя готелю на LangGraph

Практичне завдання №1 курсу «Автономні AI-агенти»: агентна система з ReAct, Plan-and-Execute, пам'яттю, базою знань і підтвердженням людиною.

## 1. Опис проєкту

Агент — асистент гостя готелю. Він показує бронювання гостя, перевіряє вільні номери й ціну, рахує суму повернення, бронює і скасовує номери, а правила готелю шукає в базі знань. Бронювання і скасування зачіпають гроші гостя, тому перед ними граф зупиняється і чекає рішення людини.

У проєкті два агенти на LangGraph:

- **ReAct** — цикл «LLM → інструменти → LLM» із запобіжниками;
- **Plan-and-Execute** — planner складає план, executor виконує кожен крок тим самим ReAct-агентом, replanner після кроку вирішує, що робити далі.

Обидва користуються тими самими інструментами, пам'яттю (`SqliteSaver`), базою знань (ChromaDB) і логером траєкторій. Модель — OpenAI `gpt-4.1` через `langchain-openai`, embeddings — `text-embedding-3-large`.

| Що здаю | Де |
|---|---|
| Код рішення | `domain/`, `agents/`, `main.py`, `config.py` |
| Сценарії кожного пункту завдання на живій моделі | `demo/` |
| JSON-журнали траєкторій | `trajectories/trajectory.json` (ReAct), `trajectories/trajectory_*.json` (решта демо) |
| База знань (12 документів) | `domain/knowledge.py` |
| Вивід `pytest -v` | `pytest_output.txt` |

## 2. Інструменти і дані

| Інструмент | Що робить | Перевірка аргументів |
|---|---|---|
| `list_bookings(status)` | список бронювань гостя: усі або з одним статусом | статус — «підтверджено», «завершено» або «скасовано»; можна не вказувати |
| `check_availability(room_type, check_in, nights, guests, breakfast)` | скільки номерів вільно на дати і скільки коштує проживання | тип — «стандарт», «комфорт» або «люкс»; дата `РРРР-ММ-ДД`, не в минулому і не далі ніж за рік; ночей 1–30; гостей 1–4 |
| `calculate_refund(booking_id)` | штраф і сума повернення, якщо скасувати сьогодні | номер `HB-XXXXXX` (HB і 6 цифр) |
| `book_room(...)` | **ризиковий:** нове бронювання, з картки одразу списується повна вартість | ті самі параметри, що в `check_availability` |
| `cancel_booking(booking_id)` | **ризиковий:** скасування бронювання | номер `HB-XXXXXX` |
| `search_knowledge(query)` | пошук правил готелю в базі знань | запит не коротший за 3 символи |

Кожна схема — `BaseModel` з описами полів у `Field` і перевірками у `field_validator` (`domain/schemas.py`). Валідатори ще й нормалізують ввід: `hb 100002` стає `HB-100002`, регістр у статусі й типі номера не важливий.

Інструмент завжди повертає JSON-рядок одного формату і не кидає винятків. Помилка валідації і помилка домену (бронювання не знайдено, немає вільних номерів, забагато гостей для номера) приходять моделі як `status: error` з поясненням:

```text
{"status": "success", "data": {"booking_id": "HB-100002", "room_type": "люкс", "check_in": "2026-12-28", "days_before_check_in": 2, "paid_uah": 14700, "penalty_uah": 4900, "refund_uah": 9800, "rule": "до заїзду 1-2 дні: утримується вартість першої ночі"}}
{"status": "error", "error": "Бронювання HB-999999 не знайдено"}
{"status": "error", "error": "Помилка валідації: booking_id: Номер бронювання має формат HB-XXXXXX (HB і 6 цифр), напр. 'HB-100002'"}
```

Дані готелю — mock у `domain/hotel.py`:

- номерний фонд: 10 «стандартів» (до 2 гостей, 1800 грн за ніч), 6 «комфортів» (до 3, 2600 грн) і 2 «люкси» (до 4, 4200 грн);
- сніданок коштує 350 грн за гостя за ніч, від 7 ночей діє знижка 10%;
- скасування за 3 і більше днів до заїзду безкоштовне, за 1–2 дні утримується вартість першої ночі, у день заїзду кошти не повертаються;
- у гостя п'ять бронювань `HB-100001`…`HB-100005`: три підтверджені (заїзд через 10 днів, через 2 дні і сьогодні), одне завершене й одне скасоване. Дати рахуються від сьогодні, щоб приклади не застарівали;
- частину номерів займають інші гості: наприклад, через 2–4 дні від сьогодні вільних люксів немає.

## 3. Архітектура

### ReAct — `agents/react_agent.py`

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    agent(agent)
    tools(tools)
    risky_tools(risky_tools<hr/><small><em>__interrupt = before</em></small>)
    partial_answer(partial_answer)
    __end__([<p>__end__</p>]):::last
    __start__ --> agent;
    agent -.-> __end__;
    agent -.-> partial_answer;
    agent -.-> risky_tools;
    agent -.-> tools;
    risky_tools --> agent;
    tools -.-> agent;
    tools -.-> risky_tools;
    partial_answer --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

| Вузол | Що робить |
|---|---|
| `agent` | перевіряє запобіжники і викликає LLM з `bind_tools`: модель або просить інструменти, або відповідає гостю |
| `tools` | виконує інструменти на читання і повертає результати моделі |
| `risky_tools` | виконує `book_room` і `cancel_booking`; перед цим вузлом граф зупиняється (`interrupt_before`) |
| `partial_answer` | після зупинки запобіжником дає часткову відповідь без інструментів |

System prompt (`agents/prompts.py`) доменний: мета асистента, політики (дані лише з інструментів, ціну й суму повернення не рахувати самостійно, правила шукати в базі знань), ліміт кроків, non-goals і критерій завершення.

Запобіжники (`agents/safety.py`). Лічильники лежать у стані графа, тому переживають паузу й відновлення:

| Запобіжник | Значення | Як спрацьовує |
|---|---|---|
| `max_steps` | 10 викликів LLM на запит | перевіряється у вузлі `agent` перед викликом LLM |
| `timeout` | 120 с на запит | там само; час вузлів накопичується в `time_spent` |
| зациклення | 3 однакові виклики поспіль | третій виклик не виконується |

Після зупинки агент не падає: причина записується в `stop_reason`, а `partial_answer` відповідає тим, що вже вдалося з'ясувати.

### Plan-and-Execute — `agents/plan_execute.py`

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    planner(planner)
    executor(executor)
    replanner(replanner)
    finalize(finalize)
    __end__([<p>__end__</p>]):::last
    __start__ --> planner;
    executor --> replanner;
    planner -.-> executor;
    planner -.-> finalize;
    replanner -.-> executor;
    replanner -.-> finalize;
    finalize --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

| Вузол | Що робить |
|---|---|
| `planner` | `with_structured_output(Plan)`: ціль запиту і до 5 кроків |
| `executor` | виконує перший крок плану вкладеним ReAct-графом і дописує результат у `past_steps` |
| `replanner` | `with_structured_output(ReplanDecision)`: `continue`, `replan` з новими кроками або `finish`. Якщо кроків не лишилось, LLM не викликається |
| `finalize` | складає відповідь гостю з результатів кроків |

```python
class Plan(BaseModel):
    goal: str = Field(description="Що потрібно гостю, одним реченням")
    steps: list[str] = Field(description="Кроки плану по порядку; кожен крок - одна конкретна дія")


class ReplanDecision(BaseModel):
    reasoning: str = Field(description="Коротке пояснення рішення")
    action: Literal["continue", "replan", "finish"] = Field(...)
    updated_steps: list[str] = Field(...)
```

Валідатори (`agents/plan_schemas.py`) прибирають порожні кроки, обрізають план до 5 кроків і перетворюють `replan` без нових кроків на `continue`. Ліміт `max_steps` тут рахує виконані кроки плану, а кожен крок має ще й власні запобіжники ReAct.

### Траєкторія — `agents/logger.py`

Кожен вузол обох графів записує свій крок, рішення людини теж потрапляє в журнал (вузол `human_review`). Запуск у JSON має поля `agent`, `query`, `thread_id`, `total_steps`, `total_time_ms` і список кроків `trajectory`. Крок із `trajectories/trajectory_hitl.json`:

```json
{
  "step": 2,
  "node": "human_review",
  "input": "Скасувати бронювання HB-100001 (стандарт, заїзд 2027-01-05): штраф 0 грн, повернення 3600 грн",
  "output": "підтверджено",
  "tool_calls": [
    {"name": "cancel_booking", "args": {"booking_id": "HB-100001"}, "id": "call_B2mQTChtLVFimytmm8j4uQCF", "type": "tool_call"}
  ],
  "timestamp": "2026-12-26T18:43:32.582443+00:00",
  "duration_ms": 6,
  "elapsed_ms": 881
}
```

## 4. Пам'ять, база знань, human-in-the-loop

### Пам'ять: SqliteSaver

Граф компілюється з `SqliteSaver` на файлі `agent_state.db` (`get_checkpointer()` у `config.py`), сесії розрізняються за `thread_id`.

| Що | Як показано |
|---|---|
| стан між запитами | у `demo_react` після першого запиту граф відкривається заново, і на «Скільки мені повернуть, якщо я скасую кожне з них?» агент рахує повернення для тих самих трьох бронювань |
| відновлення після переривання | у `demo_plan_execute` виконання обривається після першого кроку плану (`ask(..., stop_after="executor")`), `resume()` продовжує з останнього checkpoint |
| snapshot | `print_state()` читає знімок сесії через `get_state()` |

Вивід тут і далі — з прогонів 26.12.2026. Він скорочений: довгі рядки обрізано (`…`), частину рядків пропущено. Обрив після першого кроку плану, стан сесії та продовження:

```text
[STEP 1] check_availability: тип номера — комфорт, дати — 2027-01-15 по 2027-01-18, кількість гостей — 2, зі сніданком
[CRASH] виконання обірвано після вузла executor
[UNFINISHED] запит обірвано перед вузлом replanner
[RESTART] граф відкрито заново, стан читається з файлу
[STATE] thread_id: plan-crash
[STATE] наступний вузол: ('replanner',)
    [x] check_availability: тип номера — комфорт, дати — 2027-01-15 по 2027-01-18, кількість гостей — 2, зі сніданком
    [ ] search_knowledge: знайти інформацію про наявність паркінгу в готелі
[REPLAN] continue: Гість запитав про наявність паркінгу, а також про ціну номера. …
[STEP 2] search_knowledge: знайти інформацію про наявність паркінгу в готелі
[FINAL_ANSWER] Номер категорії "комфорт" для двох осіб з 15 по 18 січня 2027 року зі сніданком доступний, загальна вартість за 3 ночі становить 9900 грн.
…
[STEPS] 2
```

Після відновлення перший крок удруге не виконувався: його результат уже лежав у checkpoint.

### База знань і agentic RAG

`domain/knowledge.py` створює в ChromaDB колекцію `hotel_rules` (`PersistentClient`, папка `chroma_db/`) із 12 документів: заселення і виселення, ранній заїзд і пізній виїзд, скасування, оплата, діти, тварини, сніданок, паркінг, куріння, знижки, трансфер, типи номерів. `search_knowledge` повертає три найближчі документи.

Окремого кроку «пошук» у графі немає: `search_knowledge` — один з інструментів, і модель сама вирішує, коли він потрібен.

| Запит | Які інструменти викликала модель |
|---|---|
| Які в мене підтверджені бронювання? | `list_bookings` |
| Чи можна приїхати з собакою і о котрій годині заселення? | `search_knowledge` двічі |
| Які в мене підтверджені бронювання, скільки повернуть за скасування кожного і чи можна в номер люкс із собакою? | `list_bookings`, `search_knowledge`, `calculate_refund` тричі |

Перші два запити — з `demo_react` (`trajectories/trajectory.json`), третій — задача з `demo_compare` (`trajectories/trajectory_compare.json`). На 12 перевірочних запитах (`python -m domain.knowledge`) потрібний документ був першим в 11 випадках і в трійці в усіх 12.

### Human-in-the-loop

Ризикові виклики йдуть в окремий вузол `risky_tools`, а граф скомпільовано з `interrupt_before=["risky_tools"]`. На паузі людина бачить, що саме станеться і скільки це коштує.

| Рішення | Що відбувається |
|---|---|
| `approve()` | граф продовжується з checkpoint і виконує дію |
| `reject(причина)` | через `update_state(..., as_node="risky_tools")` замість результату записується відмова: дія не виконується, модель пояснює гостю причину |

У Plan-and-Execute пауза вкладеного ReAct зупиняє весь план, після рішення він продовжується з того самого кроку. Стан паузи лежить у `agent_state.db`, тому рішення може ухвалити інший процес (приклад у розділі 6). Поки дія чекає, нове запитання в цій сесії не приймається.

## 5. Інструкція запуску

Потрібен Python 3.11 або новіший (перевіряв на 3.13).

1. Перейти в папку проєкту: `cd practical1_hotel_agent`.
2. Створити й активувати віртуальне оточення: `python3 -m venv .venv`, далі `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).
3. Встановити залежності: `pip install -r requirements.txt`.
4. Налаштувати ключ: `cp .env.example .env` і вписати свій `OPENAI_API_KEY`. Модель задається там само: `LLM_MODEL=gpt-4.1`.
5. Запустити тести: `pytest -v`.
6. Поставити агенту запитання: `python main.py ask "Які в мене підтверджені бронювання?"`.

Файл `agent_state.db` і папка `chroma_db/` створюються самі при першому запуску. Для бази знань 12 документів проходять через embeddings, тому ключ потрібен і тут.

| Команда | Що показує | Потрібен ключ |
|---|---|---|
| `pytest -v` | 148 тестів | ні |
| `python -m demo.demo_tools` | успішні й відхилені виклики інструментів | ні |
| `python -m domain.knowledge` | база знань і 12 перевірочних запитів пошуку | так |
| `python -m demo.demo_react` | цикл ReAct, пошук у базі знань, пам'ять між запитами | так |
| `python -m demo.demo_safety` | три запобіжники | так |
| `python -m demo.demo_hitl` | approve, reject і пауза, що переживає перезапуск графа | так |
| `python -m demo.demo_plan_execute` | план, рішення replanner, обрив і відновлення, рішення людини | так |
| `python -m demo.demo_compare` | ReAct проти Plan-and-Execute на одній задачі | так |
| `python -m demo.demo_async` | async-версія: запити по черзі й одночасно | так |
| `python -m demo.demo_fallback` | запасний пошук, коли ChromaDB недоступна | так |
| `python -m demo.demo_graphs` | Mermaid-діаграми обох графів | так |

`demo_graphs` модель не викликає, але без ключа не створюється клієнт OpenAI. Демо з агентом пишуть журнали в папку `trajectories/`: `demo_react` — у `trajectory.json`, решта — у `trajectory_*.json`.

## 6. Приклади використання

Дата заїзду в запиті не може бути в минулому, тому дати в прикладах — від дня прогону.

### Командний рядок

| Команда | Що робить |
|---|---|
| `python main.py ask "запит"` | ставить агенту запитання |
| `python main.py state` | показує збережений стан сесії |
| `python main.py approve` | підтверджує ризикову дію, яка чекає |
| `python main.py reject "причина"` | відхиляє її |
| `python main.py resume` | продовжує обірваний запит |

Параметри: `--agent react` (типово) або `--agent plan`, `--thread назва` (типово `cli`). Кожна команда — окремий процес, стан сесії між ними зберігає `agent_state.db`.

```text
$ python main.py ask 'Скасуй бронювання HB-100002' --thread guest-7
[TOOL_CALL] cancel_booking({'booking_id': 'HB-100002'})
[WAITING_APPROVAL] Скасувати бронювання HB-100002 (люкс, заїзд 2026-12-28): штраф 4900 грн, повернення 9800 грн

$ python main.py state --thread guest-7
[STATE] thread_id: react-guest-7
[STATE] наступний вузол: ('risky_tools',)
[STATE] повідомлень в історії: 2
[WAITING_APPROVAL] Скасувати бронювання HB-100002 (люкс, заїзд 2026-12-28): штраф 4900 грн, повернення 9800 грн

$ python main.py ask 'Які в мене ще є бронювання?' --thread guest-7
[ERROR] У сесії react-guest-7 є незавершений запит: спершу approve(), reject() або resume()

$ python main.py approve --thread guest-7
[TOOL_CALL_RESULT] {"status": "success", "data": {"booking_id": "HB-100002", "status": "скасовано", …
[FINAL_ANSWER] Бронювання HB-100002 скасовано. Згідно з правилами, оскільки до заїзду залишалося 1-2 дні, утримується вартість першої ночі (штраф — 4900 грн). …
[STEPS] 2
```

### З коду

```python
from agents.react_agent import build_react_agent
from agents.session import approve, ask, print_result
from config import get_checkpointer

app = build_react_agent(checkpointer=get_checkpointer())
print_result(ask(app, "Які в мене підтверджені бронювання?", "guest-1"))
print_result(ask(app, "Скасуй перше з них.", "guest-1"))  # пауза перед cancel_booking
print_result(approve(app, "guest-1"))  # або reject(app, "guest-1", "причина")
```

Для Plan-and-Execute замість `build_react_agent` береться `build_plan_execute_agent` з `agents.plan_execute`, решта функцій ті самі.

### ReAct: два запити однієї сесії

```text
[USER] Які в мене підтверджені бронювання?
[TOOL_CALL] list_bookings({'status': 'підтверджено'})
[FINAL_ANSWER] У вас є такі підтверджені бронювання:
…
[STEPS] 2

[RESTART] граф відкрито заново, стан читається з agent_state.db

[USER] Скільки мені повернуть, якщо я скасую кожне з них?
[TOOL_CALL] calculate_refund({'booking_id': 'HB-100001'})
[TOOL_CALL] calculate_refund({'booking_id': 'HB-100002'})
[TOOL_CALL] calculate_refund({'booking_id': 'HB-100003'})
[FINAL_ANSWER] Ось суми повернення у разі скасування кожного бронювання:

1. HB-100001 (стандарт, заїзд 5 січня 2027): повернуть 3600 грн (безкоштовне скасування, оскільки до заїзду більше 3 днів).
2. HB-100002 (люкс, заїзд 28 грудня 2026): повернуть 9800 грн (утримується вартість першої ночі — 4900 грн, оскільки до заїзду 2 дні).
3. HB-100003 (комфорт, заїзд 26 грудня 2026): повернення не буде, оскільки скасування в день заїзду.
…
[STEPS] 2
```

### Plan-and-Execute: план із ризиковими кроками

```text
[USER] Скасуй бронювання HB-100003 і забронюй стандарт на двох з 2027-01-25 на 2 ночі.
[PLAN] 1. cancel_booking: Скасувати бронювання HB-100003.
[PLAN] 2. check_availability: Перевірити наявність стандартного номера на 2 особи з 2027-01-25 на 2 ночі.
[PLAN] 3. book_room: Забронювати стандартний номер на 2 особи з 2027-01-25 на 2 ночі.
[STEP 1] cancel_booking: Скасувати бронювання HB-100003.
[TOOL_CALL] cancel_booking({'booking_id': 'HB-100003'})
[WAITING_APPROVAL] Скасувати бронювання HB-100003 (комфорт, заїзд 2026-12-26): штраф 2600 грн, повернення 0 грн
[HUMAN] approve
[REPLAN] continue: Бронювання HB-100003 успішно скасовано, хоча повернення коштів не буде. …
[STEP 2] check_availability: Перевірити наявність стандартного номера на 2 особи з 2027-01-25 на 2 ночі.
[REPLAN] continue: Бронювання HB-100003 успішно скасовано, повернення не буде. …
[STEP 3] book_room: Забронювати стандартний номер на 2 особи з 2027-01-25 на 2 ночі.
[TOOL_CALL] book_room({'room_type': 'стандарт', 'check_in': '2027-01-25', 'nights': 2, 'guests': 2})
[WAITING_APPROVAL] Забронювати номер 'стандарт' з 2027-01-25 на 2 ноч., гостей: 2: з картки буде списано 3600 грн
[HUMAN] reject
[STEP_RESULT] Бронювання стандартного номера на 2 особи з 25 січня 2027 року не виконано, оскільки ви не підтвердили оплату. …
[STEPS] 3
```

### Plan-and-Execute: replanner змінює план

```text
[USER] Хочу люкс на двох з 2026-12-28 на 3 ночі: перевір, чи він вільний, і забронюй. Якщо люкс зайнятий, запропонуй вільний номер іншого типу на ці ж дати, але його не бронюй.
[PLAN] 1. check_availability: тип номера — люкс, дати — 2026-12-28 по 2026-12-31, кількість гостей — 2
[PLAN] 2. book_room: тип номера — люкс, дати — 2026-12-28 по 2026-12-31, кількість гостей — 2 (тільки якщо люкс вільний)
[PLAN] 3. check_availability: дати — 2026-12-28 по 2026-12-31, кількість гостей — 2 (тільки якщо люкс зайнятий, щоб знайти інший вільний номер)
[STEP 1] check_availability: тип номера — люкс, дати — 2026-12-28 по 2026-12-31, кількість гостей — 2
[STEP_RESULT] Люкс на двох на дати з 28 грудня по 31 грудня 2026 року — зайнятий, вільних номерів цього типу немає.
[REPLAN] replan: Люкс зайнятий, тому крок book_room (забронювати люкс) виконувати не потрібно. …
[NEW_PLAN] 1. check_availability: дати — 2026-12-28 по 2026-12-31, кількість гостей — 2 (знайти інший вільний номер)
[STEP 2] check_availability: дати — 2026-12-28 по 2026-12-31, кількість гостей — 2 (знайти інший вільний номер)
[FINAL_ANSWER] На жаль, люкс на двох на дати з 28 грудня по 31 грудня 2026 року вже зайнятий. Проте на ці дати є вільні номери інших типів: стандарт (від 1800 грн/ніч) і комфорт (від 2600 грн/ніч). …
[STEPS] 2
```

На запит «Забронюй люкс на двох з 2026-12-28 на 3 ночі.» replanner після першого кроку обрав `finish`, і до `book_room` план не дійшов. Наприкінці демо друкує рішення replanner у кожному сценарії:

```text
plan-demo   ['continue', 'continue']
plan-if     ['replan']
plan-busy   ['finish']
plan-crash  ['continue']
plan-hitl   ['continue', 'continue']
```

Приклад ReAct є в `trajectories/trajectory.json`, обидва приклади Plan-and-Execute — у `trajectories/trajectory_plan.json`. Решту сценаріїв (запобіжники, async, fallback) показують демо з розділу 5.

## 7. Додаткові завдання

**ReAct проти Plan-and-Execute.** Задача одна: «Які в мене підтверджені бронювання, скільки повернуть за скасування кожного і чи можна в номер люкс із собакою?». Кожен агент виконав її тричі в новій сесії, у таблиці середнє. Якість — скільки із семи очікуваних фактів є у відповіді: три номери бронювань, три суми повернення і правило про тварин у люксі.

| Показник | ReAct | Plan-and-Execute | P&E / ReAct |
|---|---|---|---|
| Виклики LLM | 3 | 10 | 3.3 |
| Виклики інструментів | 5 | 5 | 1.0 |
| Кроків у траєкторії | 5 | 16 | 3.2 |
| Токени (вхід + вихід) | 10 234 | 22 734 | 2.2 |
| Час, с | 4.4 | 10.6 | 2.4 |
| Якість: фактів із 7 | 7 | 7 | 1.0 |

Якість однакова, але Plan-and-Execute витратив у 2.2 раза більше токенів і працював у 2.4 раза довше: додаткові виклики йдуть на план, рішення replanner після кожного кроку і складання відповіді. Розкид між запусками малий: у ReAct 4.1–4.6 с, у Plan-and-Execute 10.3–10.8 с.

**Async** (`agents/async_session.py`). Той самий граф працює з `AsyncSqliteSaver` і `ainvoke`. Три запити різних сесій по черзі зайняли 8.3 с, одночасно через `asyncio.gather` — 3.2 с. Ризикова дія зупинилась в async-версії, а підтвердила її синхронна: файл стану в них спільний.

**Fallback** (`agents/agent_tools.py`). Якщо `search_knowledge` повертає помилку, `run_tool` сам викликає запасний `search_knowledge_keywords` — пошук за збігом слів без embeddings. На перевірочних запитах він знайшов потрібний документ в 11 з 12. Коли ChromaDB була недоступна, обидва виклики `search_knowledge` перейшли на запасний інструмент, і агент правильно відповів і про собаку, і про паркінг.

**Візуалізація графів.** Діаграми в розділі 3 — вивід `get_graph().draw_mermaid()` (`python -m demo.demo_graphs`).

## 8. Тести

`pytest -v`: 148 тестів, усі проходять без ключа і мережі. Замість LLM у тестах скриптована модель (`tests/fake_llm.py`), замість embeddings OpenAI — `FakeEmbedding` у `tests/test_knowledge.py`. Повний вивід — у `pytest_output.txt`.

| Файл | Тестів | Що перевіряє |
|---|---|---|
| `test_schemas.py` | 24 | валідація Pydantic-схем |
| `test_tools.py` | 25 | інструменти: розрахунки, помилки домену, формат відповіді |
| `test_knowledge.py` | 11 | база знань і `search_knowledge` |
| `test_safety.py` | 15 | ліміт кроків, тайм-аут, зациклення, логер |
| `test_react_loop.py` | 12 | цикл ReAct, помилки інструментів, запобіжники в графі |
| `test_react_memory.py` | 8 | `SqliteSaver`: пам'ять, відновлення, `get_state` |
| `test_hitl.py` | 13 | пауза, approve і reject |
| `test_plan_execute.py` | 19 | planner, executor, replanner, обрив і пауза в плані |
| `test_fallback.py` | 7 | запасний інструмент |
| `test_async.py` | 5 | `AsyncSqliteSaver` і `ainvoke` |
| `test_compare.py` | 4 | підрахунок показників порівняння |
| `test_main.py` | 5 | команди `main.py` |

## 9. Відповідність критеріям

| № | Вимога | Код | Чим перевірити |
|---|---|---|---|
| 1 | Структурований код, коментарі українською | модулі по папках `domain/`, `agents/`, `demo/`, `tests/` | структура в розділі 11 |
| 2 | Інструменти з Pydantic v2, обробка помилок, `{status, data/error}` | `domain/schemas.py`, `domain/tools.py`: 5 доменних інструментів і пошук у базі знань | `demo_tools` |
| 3 | ReAct у LangGraph, `max_steps=10`, `timeout=120`, виявлення повторів, JSON-траєкторія | `agents/react_agent.py`, `agents/safety.py`, `agents/logger.py` | `demo_react`, `demo_safety`, `trajectories/trajectory.json` |
| 4 | Plan-and-Execute, `Plan` і `ReplanDecision` через `with_structured_output` | `agents/plan_execute.py`, `agents/plan_schemas.py` | `demo_plan_execute` |
| 5 | `SqliteSaver`: стан між запитами, відновлення, `get_state()` | `config.py`, `agents/session.py` | `demo_react`, `demo_plan_execute` |
| 6 | Agentic RAG із ChromaDB, 12 документів | `domain/knowledge.py` | `python -m domain.knowledge`, `demo_react` |
| 7 | Human-in-the-loop: `interrupt_before`, approve і reject | `agents/react_agent.py`, `agents/hitl.py`, `agents/session.py` | `demo_hitl`, команди `main.py` |
| 8 | pytest і README | `tests/`, `pytest_output.txt`, `README.md` | `pytest -v` |
| + | ReAct проти Plan-and-Execute в цифрах | `demo/demo_compare.py` | `demo_compare` |
| + | Async, fallback, візуалізація графів | `agents/async_session.py`, `agents/agent_tools.py`, `demo/demo_graphs.py` | `demo_async`, `demo_fallback`, `demo_graphs` |

Демо запускаються як `python -m demo.<назва>` (розділ 5).

## 10. Висновки та обмеження

- **Що працює:**
  - некоректні аргументи відхиляє схема, помилки домену повертає сам інструмент, і модель в обох випадках отримує JSON з поясненням;
  - кожен із трьох запобіжників зупиняє агента й закінчується частковою відповіддю;
  - після повторного відкриття графа агент продовжує розмову зі стану у файлі, а обірваний запит завершує з checkpoint без повторного виклику інструмента;
  - у базу знань агент ходить лише тоді, коли запитання стосується правил готелю;
  - перед `book_room` і `cancel_booking` граф зупиняється: після approve дія виконується, після reject дані не змінюються;
  - у `demo_plan_execute` replanner ухвалив усі три рішення: `continue`, `replan` і `finish` (запуски `plan-demo`, `plan-if` і `plan-busy` у `trajectories/trajectory_plan.json`).
- **Що обрати:** для коротких запитів гостя ReAct вигідніший: відповідь тієї самої якості він дає за втричі меншу кількість викликів LLM. Plan-and-Execute корисний іншим: план видно наперед і в стані сесії, а replanner може зупинити роботу до ризикового кроку, який уже не має сенсу.
- **Обмеження:**
  - дані готелю тестові й живуть у пам'яті процесу: після перезапуску бронювання повертаються до початкового стану, зберігається лише стан сесій;
  - відповіді моделі відрізняються від запуску до запуску: на запиті з умовою replanner обрав `replan` у трьох запусках із п'яти, у двох інших залишив план без змін, і зайвий крок завершився без виклику інструмента;
  - planner закладає в план кроки з умовою («тільки якщо люкс вільний»), хоча умову мав би перевіряти replanner;
  - тайм-аут і ліміт кроків перевіряються перед викликом LLM і не переривають його посередині;
  - в async-версії асинхронні лише виклик графа і checkpointer, а `approve()` і `reject()` є тільки синхронні;
  - fallback зроблено лише для пошуку в базі знань, і запасний пошук не розуміє синонімів;
  - агентів порівняно на одній задачі і трьох запусках, на довших задачах співвідношення може бути іншим.
- **Що можна покращити:**
  - зберігати бронювання в базі даних, щоб вони переживали перезапуск разом зі станом сесій;
  - прибрати з плану умовні кроки, щоб умову перевіряв лише replanner;
  - додати async-версії `approve()` і `reject()`;
  - додати запасні варіанти для інших інструментів і порівняти агента на кількох LLM-провайдерах.

## 11. Структура файлів

```text
practical1_hotel_agent/
├── README.md
├── main.py                         # командний рядок агента
├── config.py                       # шляхи, модель, SqliteSaver
├── domain/
│   ├── hotel.py                    # mock-дані готелю і розрахунки
│   ├── schemas.py                  # Pydantic-схеми інструментів
│   ├── tools.py                    # п'ять доменних інструментів
│   ├── knowledge.py                # база знань у ChromaDB і search_knowledge
│   └── keyword_search.py           # запасний пошук за збігом слів
├── agents/
│   ├── react_agent.py              # граф ReAct
│   ├── plan_execute.py             # граф Plan-and-Execute
│   ├── plan_schemas.py             # Plan і ReplanDecision
│   ├── prompts.py                  # промпти обох агентів
│   ├── safety.py                   # ліміт кроків, тайм-аут, зациклення
│   ├── agent_tools.py              # набір інструментів і fallback
│   ├── hitl.py                     # пауза перед ризиковою дією
│   ├── session.py                  # ask, resume, approve, reject, стан сесії
│   ├── async_session.py            # ask_async
│   └── logger.py                   # запис траєкторії в JSON
├── demo/                           # сценарії для запуску з термінала
├── tests/                          # 148 тестів pytest
├── trajectories/
│   ├── trajectory.json             # журнал запусків ReAct (demo_react)
│   └── trajectory_*.json           # журнали решти демо і командного рядка
├── pytest_output.txt               # вивід pytest -v
├── requirements.txt
├── pytest.ini
└── .env.example
```
