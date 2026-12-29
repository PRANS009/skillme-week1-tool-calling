# SkillMe Week 1 — Submission Pack

## LinkedIn caption

I completed Week 1 of the SkillMe AI Engineer Internship: **My First Tool-Calling LLM Call**.

I built a Python CLI application using the Google Gemini API and the official Google Gen AI SDK. Instead of answering every question directly, Gemini receives a tool schema and decides when the `lookup_order_status()` Python function is needed.

The application validates the model-generated arguments, executes the registered function against six fictional sample orders, sends the structured result back to Gemini, and displays Gemini's final natural-language response. It also handles unknown orders without making up order information.

This helped me understand:
- How function declarations and JSON schemas guide an LLM.
- The difference between a model-requested tool call and application-side execution.
- How structured function results are returned to the model.
- Why tool allow-lists, input validation, bounded execution, and secret management matter.

#SkillMe #AIEngineering #Python #GeminiAPI #LLM #FunctionCalling #GenerativeAI

> Before publishing, add your repository URL and only describe tests/live API checks that you have personally verified.

## 30–60 second demo script

**0–5 sec — Intro**  
"Hi, this is my SkillMe Week 1 project: my first Gemini tool-calling application."

**5–15 sec — Known order**  
Run `python -m app.main`, then ask: `What is the status of order A123?` Point out the `[Tool Called]` line and the structured Python result.

**15–25 sec — Unknown order**  
Ask: `Can you check order A999?` Show that the tool returns `Order not found` and the assistant does not invent details.

**25–35 sec — Normal chat**  
Ask: `Hello!` Show that a regular message can be answered without an order lookup.

**35–50 sec — Tests**  
In another terminal run `python -m pytest -v` and show the test summary.

**50–60 sec — Close**  
"This project taught me how an LLM chooses a tool, how Python safely executes it, and how the result comes back to the model."

## Suggested terminal screenshots

1. Project structure (`find . -maxdepth 3 -type f`, excluding `.venv`).
2. Successful known-order tool call showing the structured result.
3. Unknown-order response showing no fabricated record.
4. Offline pytest summary.

Do not show `.env`, API keys, shell history containing secrets, or account identifiers.
