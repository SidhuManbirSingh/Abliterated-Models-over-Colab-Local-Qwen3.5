# Private Qwen Chat (Colab GPU + Automatic Local PC Fallback)

Minimalist SF Pro local chat UI with Dark/Light mode. Connects privately to your Google Colab GPU runtime when online, and **automatically falls back to a local Ollama Docker container on your PC** whenever Colab is offline or returns `502`.

## Quick Start

```powershell
cd E:\qwen
docker compose up -d --build
```

Then open **http://127.0.0.1:3080**.

## Containers in Docker Desktop (`qwen` stack)
- **`private-qwen-14b-chat`** (`127.0.0.1:3080`) — Web UI + smart auto-fallback proxy
- **`local-qwen-ollama`** (`127.0.0.1:11434`) — Local fallback LLM engine with persistent volume `ollama_data`

## Pull / Change Local Fallback Model
```powershell
docker exec -it local-qwen-ollama ollama pull hf.co/mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF:Q4_K_M
```
Or switch models / routing mode (`Auto`, `Colab Only`, `Local Only`) live inside **Settings**.
