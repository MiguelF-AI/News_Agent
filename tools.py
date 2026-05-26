
import json
import re
from datetime import datetime, timedelta

import feedparser
import httpx
from langchain_core.tools import tool


@tool
def search_news(query: str, limit: int = 5) -> str:
    """Busca noticias en Hacker News usando la API pública de Algolia.

    Retorna las noticias más relevantes para la consulta dada,
    incluyendo título, URL, puntos y fecha de publicación.

    Args:
        query: Término de búsqueda (ej: "Python", "AI", "machine learning").
        limit: Número máximo de resultados a retornar (por defecto 5).

    Returns:
        Texto formateado con los resultados de búsqueda, o un mensaje
        de error si la petición falla.
    """
    try:
        url = "https://hn.algolia.com/api/v1/search"
        params = {
            "query": query,
            "tags": "story",
            "hitsPerPage": limit,
        }
        response = httpx.get(url, params=params, timeout=15.0)
        response.raise_for_status()
        data = response.json()

        hits = data.get("hits", [])
        if not hits:
            return f"No se encontraron noticias para: '{query}'"

        results = []
        for i, hit in enumerate(hits, 1):
            title = hit.get("title", "Sin título")
            story_url = hit.get("url", "Sin URL")
            points = hit.get("points", 0)
            created_at = hit.get("created_at", "Fecha desconocida")
            # Formatear fecha a YYYY-MM-DD si es posible
            if created_at and created_at != "Fecha desconocida":
                try:
                    dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    created_at = dt.strftime("%Y-%m-%d")
                except (ValueError, AttributeError):
                    pass

            results.append(
                f"{i}. **{title}**\n"
                f"   URL: {story_url}\n"
                f"   Puntos: {points} | Fecha: {created_at}"
            )

        header = f" Resultados de búsqueda para '{query}' ({len(hits)} encontrados):\n"
        return header + "\n\n".join(results)

    except httpx.HTTPStatusError as e:
        return f"Error HTTP al buscar noticias: {e.response.status_code} - {e.response.text}"
    except httpx.RequestError as e:
        return f"Error de conexión al buscar noticias: {str(e)}"
    except Exception as e:
        return f"Error inesperado al buscar noticias: {str(e)}"


@tool
def fetch_rss(feed_url: str, limit: int = 5) -> str:
    """Lee y parsea un feed RSS público.

    Feeds de ejemplo útiles:
    - BBC News: https://feeds.bbci.co.uk/news/rss.xml
    - HackerNews: https://hnrss.org/frontpage
    - Reddit Tech: https://www.reddit.com/r/technology/.rss

    Args:
        feed_url: URL del feed RSS a leer.
        limit: Número máximo de entradas a retornar (por defecto 5).

    Returns:
        Texto formateado con las entradas del feed, incluyendo título,
        enlace, resumen (primeros 200 caracteres) y fecha.
    """
    try:
        feed = feedparser.parse(feed_url)

        if feed.bozo and not feed.entries:
            return f"Error al parsear el feed RSS: {feed.bozo_exception}"

        entries = feed.entries[:limit]
        if not entries:
            return f"No se encontraron entradas en el feed: {feed_url}"

        feed_title = feed.feed.get("title", "Feed desconocido")
        results = []
        for i, entry in enumerate(entries, 1):
            title = entry.get("title", "Sin título")
            link = entry.get("link", "Sin enlace")

            # Obtener resumen, limpiar HTML básico y truncar a 200 chars
            summary = entry.get("summary", entry.get("description", "Sin resumen"))
            summary = re.sub(r"<[^>]+>", "", summary)  # Eliminar tags HTML
            summary = summary.strip()
            if len(summary) > 200:
                summary = summary[:200] + "..."

            # Obtener fecha
            published = entry.get("published", entry.get("updated", "Fecha desconocida"))
            # Intentar formatear fecha a YYYY-MM-DD
            if published != "Fecha desconocida":
                try:
                    from email.utils import parsedate_to_datetime
                    dt = parsedate_to_datetime(published)
                    published = dt.strftime("%Y-%m-%d")
                except Exception:
                    pass  # Mantener la fecha original si no se puede parsear

            results.append(
                f"{i}. **{title}**\n"
                f"   Link: {link}\n"
                f"   Resumen: {summary}\n"
                f"   Fecha: {published}"
            )

        header = f" Feed RSS: {feed_title} ({len(entries)} entradas):\n"
        return header + "\n\n".join(results)

    except Exception as e:
        return f"Error al leer el feed RSS '{feed_url}': {str(e)}"


@tool
def summarize_articles(text: str, max_points: int = 5) -> str:
    """Extrae los puntos clave de un texto que contiene múltiples artículos.

    Realiza procesamiento local con operaciones de string para identificar
    y resumir los puntos principales del texto proporcionado.

    Args:
        text: Texto con uno o más artículos o noticias para resumir.
        max_points: Número máximo de puntos clave a extraer (por defecto 5).

    Returns:
        Lista numerada con los puntos principales extraídos del texto.
    """
    try:
        if not text or not text.strip():
            return "No se proporcionó texto para resumir."

        # Estrategia: dividir por separadores comunes de artículos
        # y extraer las líneas más informativas
        lines = text.strip().split("\n")
        important_lines = []

        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Priorizar líneas con contenido sustancial
            # (títulos, descripciones, no URLs puras ni metadatos cortos)
            if len(line) > 30 and not line.startswith("http"):
                # Quitar marcadores de markdown
                clean = re.sub(r"^\d+\.\s*", "", line)
                clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean)
                clean = clean.strip()
                if clean and clean not in important_lines:
                    important_lines.append(clean)

        # Si no encontramos líneas significativas, usar las primeras disponibles
        if not important_lines:
            important_lines = [
                line.strip() for line in lines
                if line.strip() and len(line.strip()) > 10
            ]

        # Seleccionar los puntos más relevantes
        selected = important_lines[:max_points]

        if not selected:
            return "No se pudieron extraer puntos clave del texto proporcionado."

        result_lines = [f" **Resumen — {len(selected)} puntos clave:**\n"]
        for i, point in enumerate(selected, 1):
            # Truncar puntos muy largos
            if len(point) > 200:
                point = point[:200] + "..."
            result_lines.append(f"{i}. {point}")

        return "\n".join(result_lines)

    except Exception as e:
        return f"Error al resumir los artículos: {str(e)}"


@tool
def filter_by_date(news_text: str, days_ago: int = 7) -> str:
    """Filtra artículos de noticias por fecha, descartando los más antiguos.

    Busca fechas en formato YYYY-MM-DD dentro del texto y mantiene
    solo los artículos cuya fecha esté dentro del rango especificado.

    Args:
        news_text: Texto con artículos que contienen fechas en formato YYYY-MM-DD.
        days_ago: Número de días hacia atrás para considerar como recientes
                  (por defecto 7 días).

    Returns:
        Texto con los artículos recientes y un resumen de cuántos se
        guardaron vs descartaron.
    """
    try:
        if not news_text or not news_text.strip():
            return "No se proporcionó texto para filtrar."

        cutoff_date = datetime.now() - timedelta(days=days_ago)

        # Dividir el texto en bloques de artículos
        # Cada artículo suele empezar con un número seguido de punto
        blocks = re.split(r"(?=\d+\.\s)", news_text)

        kept = []
        discarded = 0
        no_date = []

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            # Buscar fechas YYYY-MM-DD en el bloque
            date_matches = re.findall(r"\d{4}-\d{2}-\d{2}", block)

            if date_matches:
                # Usar la primera fecha encontrada en el bloque
                try:
                    article_date = datetime.strptime(date_matches[0], "%Y-%m-%d")
                    if article_date >= cutoff_date:
                        kept.append(block)
                    else:
                        discarded += 1
                except ValueError:
                    no_date.append(block)
            else:
                # Si no tiene fecha, lo conservamos por defecto
                no_date.append(block)

        # Construir resultado
        total = len(kept) + discarded + len(no_date)
        result_parts = [
            f" **Filtro por fecha** (últimos {days_ago} días):\n"
            f"    Conservados: {len(kept)} artículos\n"
            f"    Descartados: {discarded} artículos\n"
            f"    Sin fecha detectada: {len(no_date)} artículos\n"
            f"    Total procesados: {total}\n"
        ]

        if kept:
            result_parts.append("---\n**Artículos recientes:**\n")
            result_parts.extend(kept)

        if no_date:
            result_parts.append("\n---\n**Artículos sin fecha detectada:**\n")
            result_parts.extend(no_date)

        return "\n".join(result_parts)

    except Exception as e:
        return f"Error al filtrar por fecha: {str(e)}"


@tool
def format_output(content: str, title: str, style: str = "markdown") -> str:
    """Formatea contenido de noticias en el estilo especificado.

    Agrega título, fecha de generación y footer con fuentes al contenido.

    Args:
        content: El contenido a formatear.
        title: Título del reporte o documento.
        style: Formato de salida. Opciones: "markdown", "plain", "json".
               Por defecto "markdown".

    Returns:
        Contenido formateado en el estilo elegido con metadatos adicionales.
    """
    try:
        if not content or not content.strip():
            return "No se proporcionó contenido para formatear."

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if style == "markdown":
            output = (
                f"# {title}\n\n"
                f" *Generado el: {timestamp}*\n\n"
                f"---\n\n"
                f"{content}\n\n"
                f"---\n\n"
                f"* Generado por Agente de Noticias | "
                f"Fuentes: Hacker News API, RSS feeds públicos*"
            )

        elif style == "plain":
            output = (
                f"{title.upper()}\n"
                f"{'=' * len(title)}\n\n"
                f"Generado el: {timestamp}\n\n"
                f"{content}\n\n"
                f"---\n"
                f"Generado por Agente de Noticias | "
                f"Fuentes: Hacker News API, RSS feeds públicos"
            )

        elif style == "json":
            data = {
                "titulo": title,
                "fecha_generacion": timestamp,
                "contenido": content,
                "fuentes": [
                    "Hacker News API (hn.algolia.com)",
                    "RSS feeds públicos",
                ],
                "generado_por": "Agente de Noticias",
            }
            output = json.dumps(data, indent=2, ensure_ascii=False)

        else:
            return (
                f"Estilo '{style}' no soportado. "
                f"Usa 'markdown', 'plain' o 'json'."
            )

        return output

    except Exception as e:
        return f"Error al formatear la salida: {str(e)}"
