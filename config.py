"""
config.py — Централизованная конфигурация приложения
"""
import os


# ---------- PostgreSQL ----------
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql://user:pass@localhost/bichat')

# Easy Diffusion (локальная генерация изображений)
EASYDIFFUSION_ENABLED = True
EASYDIFFUSION_URL = os.getenv('EASYDIFFUSION_URL', 'http://localhost:9000')
EASYDIFFUSION_TIMEOUT = int(os.getenv('EASYDIFFUSION_TIMEOUT', 160))
EASYDIFFUSION_DEFAULT_STEPS = int(os.getenv('EASYDIFFUSION_STEPS', 20))
EASYDIFFUSION_DEFAULT_WIDTH = int(os.getenv('EASYDIFFUSION_WIDTH', 512))
EASYDIFFUSION_DEFAULT_HEIGHT = int(os.getenv('EASYDIFFUSION_HEIGHT', 512))

MAX_ENCRYPTED_FILE_SIZE = int(os.getenv('MAX_ENCRYPTED_FILE_SIZE', 5 * 1024 * 1024))
MAX_AUDIO_SIZE = int(os.getenv('MAX_AUDIO_SIZE', 2 * 1024 * 1024))

# VAPID для push-уведомлений
# config.py
VAPID_PRIVATE_KEY = os.getenv('VAPID_PRIVATE_KEY', '').strip()
VAPID_PUBLIC_KEY  = os.getenv('VAPID_PUBLIC_KEY', '').strip()
VAPID_SUBJECT     = os.getenv('VAPID_SUBJECT', 'mailto:default@example.com').strip()


