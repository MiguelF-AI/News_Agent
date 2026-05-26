"""
Agente de Noticias — CLI conversacional con LangGraph.

Usa NVIDIA NIM (build.nvidia.com) como LLM a través del SDK
compatible con OpenAI. Implementa un patrón ReAct (Reasoning + Acting)
donde las herramientas se describen en el prompt y el LLM indica
qué herramienta usar mediante texto estructurado.

Nota: No se usa bind_tools/ToolNode porque el endpoint de NVIDIA NIM
no soporta tool_choice="auto" del protocolo OpenAI nativo.
"""

import json
import os
import re
import sys
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from tools import (
    fetch_rss,
    filter_by_date,
    format_output,
    search_news,
    summarize_articles,
)

# Cargar variables de entorno desde .env
load_dotenv()

# ── Configuración del LLM ──────────────────────────────────────────

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    print("   Error: NVIDIA_API_KEY no encontrada.")
    print("   Crea un archivo .env con tu clave:")
    print("   NVIDIA_API_KEY=nvapi-...")
    print("   Obtén tu clave gratis en: https://build.nvidia.com")
    sys.exit(1)

llm = ChatOpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
    model="google/gemma-3n-e4b-it",
)

# ── Registro de herramientas ────────────────────────────────────────

TOOLS_REGISTRY = {
    "search_news": search_news,
    "fetch_rss": fetch_rss,
    "summarize_articles": summarize_articles,
    "filter_by_date": filter_by_date,
    "format_output": format_output,
}

# ── System prompt con formato ReAct ────────────────────────────────

SYSTEM_PROMPT = """\
Eres un agente de noticias inteligente. Tu trabajo es ayudar al usuario \
a buscar, filtrar y resumir noticias usando las herramientas disponibles.

## Herramientas disponibles

1. search_news(query: str, limit: int = 5)
   Busca noticias en Hacker News usando la API pública de Algolia.

2. fetch_rss(feed_url: str, limit: int = 5)
   Lee un feed RSS público. Feeds de ejemplo:
   - BBC: https://feeds.bbci.co.uk/news/rss.xml
   - HackerNews: https://hnrss.org/frontpage
   - Reddit tech: https://www.reddit.com/r/technology/.rss

3. summarize_articles(text: str, max_points: int = 5)
   Extrae los puntos clave de un texto con múltiples artículos.

4. filter_by_date(news_text: str, days_ago: int = 7)
   Filtra artículos por fecha, descartando los más antiguos.

5. format_output(content: str, title: str, style: str = "markdown")
   Formatea contenido en markdown, plain o json.

## Cómo usar una herramienta

Cuando necesites usar una herramienta, responde EXACTAMENTE con este formato:

Action: nombre_de_la_herramienta
Action Input: {"parametro1": "valor1", "parametro2": "valor2"}

Ejemplos:
Action: search_news
Action Input: {"query": "Python", "limit": 5}

Action: fetch_rss
Action Input: {"feed_url": "https://hnrss.org/frontpage", "limit": 5}

## Reglas importantes

- Usa UNA herramienta por turno.
- Después de recibir el resultado, puedes usar otra herramienta o dar tu respuesta final.
- Cuando tengas la respuesta final, responde directamente al usuario SIN usar el formato Action/Action Input.
- Responde siempre en español.
- Sé conciso y útil.
"""

# ── Estado del grafo ────────────────────────────────────────────────


class State(TypedDict):
    """Estado del agente conversacional."""
    messages: Annotated[list, add_messages]


# ── Funciones auxiliares para parsear acciones del LLM ──────────────


def parse_tool_call(text: str) -> tuple:
    """Extrae nombre de herramienta y argumentos del texto del LLM.

    Args:
        text: Texto de respuesta del LLM.

    Returns:
        Tupla (tool_name, tool_args) si se encontró una acción,
        o (None, None) si no hay acción en el texto.
    """
    action_match = re.search(r"Action:\s*(.+?)(?:\n|$)", text)
    if not action_match:
        return None, None

    tool_name = action_match.group(1).strip()

    # Buscar Action Input (puede estar en la misma línea o la siguiente)
    input_match = re.search(
        r"Action\s*Input:\s*(\{.*?\})",
        text,
        re.DOTALL,
    )

    if input_match:
        raw_input = input_match.group(1).strip()
        try:
            tool_args = json.loads(raw_input)
        except json.JSONDecodeError:
            # Intentar limpiar y parsear de nuevo
            cleaned = raw_input.replace("'", '"')
            try:
                tool_args = json.loads(cleaned)
            except json.JSONDecodeError:
                tool_args = {}
    else:
        # Buscar input como texto libre después de "Action Input:"
        free_match = re.search(r"Action\s*Input:\s*(.+?)(?:\n|$)", text)
        if free_match:
            raw = free_match.group(1).strip()
            # Heurística: si el tool espera 'query', usar como query
            tool_args = {"query": raw}
        else:
            tool_args = {}

    return tool_name, tool_args


def has_tool_call(text: str) -> bool:
    """Verifica si el texto contiene una llamada a herramienta."""
    return bool(re.search(r"Action:\s*\w+", text))


# ── Nodos del grafo ────────────────────────────────────────────────


def call_llm(state: State) -> dict:
    """Invoca al LLM con el historial de mensajes."""
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def execute_tool(state: State) -> dict:
    """Parsea la acción del LLM y ejecuta la herramienta correspondiente."""
    last_message = state["messages"][-1]
    text = last_message.content

    tool_name, tool_args = parse_tool_call(text)

    if tool_name is None:
        error_msg = (
            "No se pudo parsear la acción. "
            "Usa el formato: Action: nombre\\nAction Input: {\"param\": \"valor\"}"
        )
        return {"messages": [HumanMessage(content=f" {error_msg}")]}

    if tool_name not in TOOLS_REGISTRY:
        available = ", ".join(TOOLS_REGISTRY.keys())
        error_msg = (
            f"Herramienta '{tool_name}' no encontrada. "
            f"Herramientas disponibles: {available}"
        )
        return {"messages": [HumanMessage(content=f" {error_msg}")]}

    # Ejecutar la herramienta
    try:
        tool_fn = TOOLS_REGISTRY[tool_name]
        result = tool_fn.invoke(tool_args)
    except Exception as e:
        result = f"Error al ejecutar '{tool_name}': {str(e)}"

    # Devolver resultado como mensaje para que el LLM lo procese
    observation = f"Observación (resultado de {tool_name}):\n\n{result}"
    return {"messages": [HumanMessage(content=observation)]}


def should_continue(state: State) -> str:
    """Decide si continuar hacia las herramientas o terminar."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and has_tool_call(last_message.content):
        return "tools"
    return END


# ── Construcción del grafo LangGraph ────────────────────────────────

graph = StateGraph(State)
graph.add_node("llm", call_llm)
graph.add_node("tools", execute_tool)
graph.set_entry_point("llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("tools", "llm")

app = graph.compile()


# ── Extraer respuesta limpia del LLM ───────────────────────────────


def extract_final_response(messages: list) -> str:
    """Extrae la respuesta final del agente, limpiando formato de acciones.

    Recorre los mensajes de atrás hacia adelante buscando el último
    AIMessage que no sea una llamada a herramienta.
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content.strip()
            # Si el mensaje NO contiene una acción, es la respuesta final
            if not has_tool_call(content):
                return content
            # Si contiene texto antes de "Action:", extraer solo esa parte
            action_pos = content.find("Action:")
            if action_pos > 0:
                pre_action = content[:action_pos].strip()
                if pre_action:
                    return pre_action

    # Fallback: devolver el último mensaje tal cual
    return messages[-1].content if messages else "Sin respuesta."


# ── Loop CLI ────────────────────────────────────────────────────────


def main() -> None:
    """Ejecuta el loop interactivo del agente de noticias."""
    print("=" * 60)
    print("   Agente de Noticias — Powered by NVIDIA NIM")
    print("=" * 60)
    print("  Pregúntame sobre noticias, tendencias o temas de interés.")
    print("  Escribe 'salir', 'exit' o 'quit' para terminar.\n")

    # Inicializar historial con el system prompt
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    while True:
        try:
            user_input = input("Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n ¡Hasta luego!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("salir", "exit", "quit"):
            print("\n ¡Hasta luego!")
            break

        # Agregar mensaje del usuario
        messages.append(HumanMessage(content=user_input))

        try:
            # Invocar el grafo
            result = app.invoke({"messages": messages})

            # Actualizar historial con todos los mensajes del resultado
            messages = result["messages"]

            # Extraer y mostrar la respuesta final limpia
            response = extract_final_response(messages)
            print(f"\n Agente: {response}\n")

        except Exception as e:
            print(f"\n Error: {str(e)}")
            print("   Intenta de nuevo o verifica tu NVIDIA_API_KEY.\n")


if __name__ == "__main__":
    main()
