import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
import logging

# Импортируем роутер из ai_assistant
from routes.ai_assistant import router as ai_router

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Self-Improving Assistant")

# Подключаем API роутер
app.include_router(ai_router)

# Монтируем статику для интерфейса
app.mount("/static", StaticFiles(directory="static"), name="static")

# Перенаправление корневого пути на index.html
@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

if __name__ == "__main__":
    # Слушаем все интерфейсы (0.0.0.0), чтобы быть доступным извне
    uvicorn.run(app, host="0.0.0.0", port=8000)