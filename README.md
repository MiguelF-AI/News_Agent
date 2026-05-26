#  Agente de Noticias

Agente conversacional en CLI que busca, filtra y resume noticias usando **LangGraph** y **NVIDIA NIM** como LLM (via [build.nvidia.com](https://build.nvidia.com)).

##  Stack

| Componente       | Tecnología                        |
|------------------|-----------------------------------|
| Lenguaje         | Python 3.11+                      |
| Framework agente | LangGraph + LangChain             |
| LLM              | NVIDIA NIM                        |
| Noticias         | Hacker News API + RSS feeds       |
| Contenedores     | Docker + Docker Compose           |

##  Herramientas del agente

| Tool               | Descripción                                             |
|--------------------|---------------------------------------------------------|
| `search_news`      | Busca noticias en Hacker News (API de Algolia)          |
| `fetch_rss`        | Lee cualquier feed RSS público (BBC, Reddit, HN, etc.)  |
| `summarize_articles` | Extrae puntos clave de textos con múltiples artículos |
| `filter_by_date`   | Filtra artículos por fecha (descarta los más antiguos)   |
| `format_output`    | Formatea reportes en markdown, plain text o JSON         |

---

##  Ejecución local

### 1. Obtener la NVIDIA API Key (gratis)

1. Ve a [build.nvidia.com](https://build.nvidia.com)
2. Crea una cuenta (solo necesitas email)
3. En el dashboard, genera una API key (empieza con `nvapi-`)
4. La clave es gratuita en el free tier

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. Configurar la API key

```bash
cp .env.example .env
```

Edita `.env` y pega tu clave:

```
NVIDIA_API_KEY=nvapi-tu-clave-aqui
```

### 4. Ejecutar el agente

```bash
python agent.py
```

### Ejemplos de preguntas de prueba

```
Tú: Dame las 5 noticias más populares de Python hoy
Tú: Lee el RSS de HackerNews y filtra solo las de esta semana
Tú: Busca noticias de inteligencia artificial y dame un reporte en markdown
```

Para salir, escribe `salir`, `exit`, `quit` o presiona `Ctrl+C`.

---

##  Ejecución con Docker

### 1. Configurar la API key

```bash
cp .env.example .env
```

Edita `.env` y pega tu clave:

```
NVIDIA_API_KEY=nvapi-tu-clave-aqui
```

### 2. Construir la imagen

```bash
make build
```

### 3. Ejecutar el agente

```bash
make run
```

Esto inicia un contenedor interactivo con el agente de noticias.

### 4. Ejemplos de preguntas de prueba

```
Tú: Dame las 5 noticias más populares de Python hoy
Tú: Lee el RSS de HackerNews y filtra solo las de esta semana
Tú: Busca noticias de inteligencia artificial y dame un reporte en markdown
```

### 5. Salir del contenedor

Escribe `salir` o presiona `Ctrl+C`.

### 6. Limpiar todo

```bash
make clean
```

Esto elimina la imagen y los contenedores creados.

### Otros comandos útiles

| Comando       | Descripción                          |
|---------------|--------------------------------------|
| `make build`  | Construir la imagen Docker           |
| `make run`    | Ejecutar el agente interactivamente  |
| `make stop`   | Detener contenedores                 |
| `make logs`   | Ver logs del contenedor              |
| `make shell`  | Abrir una shell dentro del contenedor|
| `make clean`  | Eliminar imagen, contenedores y volúmenes |

---

##  Estructura del proyecto

```
news_agent/
├── .env.example        ← Plantilla para la API key
├── .dockerignore       ← Archivos excluidos del build Docker
├── requirements.txt    ← Dependencias de Python
├── Dockerfile          ← Imagen mínima python:3.11-slim
├── docker-compose.yml  ← Servicio con stdin interactivo
├── Makefile            ← Atajos: make build, run, stop, logs
├── tools.py            ← 5 herramientas del agente (@tool)
├── agent.py            ← Grafo LangGraph + loop CLI
└── README.md           ← Este archivo
```


##  Notas

- El `.env` **nunca** se incluye en la imagen Docker (está en `.dockerignore`)
- La API key se inyecta en runtime vía `env_file` en docker-compose
- Todo es síncrono, no se usa asyncio
- Las herramientas manejan sus propias excepciones y retornan mensajes de error descriptivos
