/**
 * script.js — улучшенный AI-чат
 * - Flex-вёрстка, устойчивая к клавиатуре
 * - Копирование кода с fallback
 * - Сохранение истории с ограничением (последние 100)
 * - Сохранение настроек (веб-поиск, рассуждения, URL)
 * - Автосохранение перед закрытием вкладки
 * - Toast-уведомления, остановка генерации, drag-and-drop
 */

(function() {
    'use strict';

    // ===== Конфигурация =====
    const CONFIG = {
        MAX_IMAGE_SIZE: 10 * 1024 * 1024,   // 10 МБ
        MAX_AUDIO_SIZE: 2 * 1024 * 1024,    // 2 МБ
        COMPRESS_IMAGE_MAX_WIDTH: 800,
        COMPRESS_IMAGE_QUALITY: 0.8,
        TYPING_DELAY: 200,
        HISTORY_KEY: 'ai_chat_history',
        SETTINGS_KEY: 'ai_chat_settings',
        MAX_HISTORY_ITEMS: 100,             // ограничение на количество сообщений
        API_CHAT: '/ai/chat',
        API_RESEARCH: '/ai/research',
        API_ENHANCE: '/ai/enhance_prompt',
        API_IMAGE: '/ai/generate_image',
    };

    // ===== DOM-элементы =====
    const DOM = {
        messages: document.getElementById('messagesContainer'),
        input: document.getElementById('messageInput'),
        sendBtn: document.getElementById('sendBtn'),
        webSearch: document.getElementById('webSearchCheck'),
        reasoning: document.getElementById('reasoningCheck'),
        urlInput: document.getElementById('urlInput'),
        attachBtn: document.getElementById('attachImageBtn'),
        imageInput: document.getElementById('imageInput'),
        recordBtn: document.getElementById('recordAudioBtn'),
        stopBtn: document.getElementById('stopGenerationBtn'),
        filePreview: document.getElementById('filePreview'),
        researchBtn: document.getElementById('researchBtn'),
        imageGenBtn: document.getElementById('imageGenBtn'),
        settingsToggle: document.getElementById('settingsToggle'),
        extendedSettings: document.getElementById('extendedSettings'),
        inputArea: document.getElementById('inputArea'),
        toastContainer: document.getElementById('toastContainer'),
    };

    // ===== Проверка критических элементов =====
    if (!DOM.messages || !DOM.input || !DOM.sendBtn) {
        console.error('Критические элементы DOM не найдены!');
        return;
    }

    // ===== Состояние =====
    const state = {
        isProcessing: false,
        isRecording: false,
        mediaRecorder: null,
        audioChunks: [],
        pendingFile: null,          // { file, type, objectUrl, dataUrl }
        currentReader: null,        // для отмены stream
        abortController: null,      // для fetch
    };

    // ===== Toast-уведомления =====
    function showToast(message, type = 'info', duration = 4000) {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.innerHTML = `
            <span>${message}</span>
            <button class="toast-close" aria-label="Закрыть">&times;</button>
        `;
        DOM.toastContainer.appendChild(toast);
        const timer = setTimeout(() => {
            if (toast.parentNode) toast.remove();
        }, duration);
        toast.querySelector('.toast-close').addEventListener('click', () => {
            clearTimeout(timer);
            toast.remove();
        });
        toast.addEventListener('click', (e) => {
            if (e.target === toast) {
                clearTimeout(timer);
                toast.remove();
            }
        });
    }

    // ===== Работа с настройками =====
    function saveSettings() {
        try {
            const settings = {
                webSearch: DOM.webSearch?.checked || false,
                reasoning: DOM.reasoning?.checked || false,
                url: DOM.urlInput?.value.trim() || '',
            };
            localStorage.setItem(CONFIG.SETTINGS_KEY, JSON.stringify(settings));
        } catch (e) {
            console.warn('Не удалось сохранить настройки', e);
        }
    }

    function loadSettings() {
        try {
            const raw = localStorage.getItem(CONFIG.SETTINGS_KEY);
            if (raw) {
                const settings = JSON.parse(raw);
                if (DOM.webSearch) DOM.webSearch.checked = !!settings.webSearch;
                if (DOM.reasoning) DOM.reasoning.checked = !!settings.reasoning;
                if (DOM.urlInput) DOM.urlInput.value = settings.url || '';
            }
        } catch (e) {
            console.warn('Не удалось загрузить настройки', e);
        }
    }

    // ===== Работа с историей =====
    function loadHistory() {
        try {
            const data = JSON.parse(localStorage.getItem(CONFIG.HISTORY_KEY) || '[]');
            if (data.length) {
                // Ограничиваем количество загружаемых (на случай, если там больше лимита)
                const limited = data.slice(-CONFIG.MAX_HISTORY_ITEMS);
                limited.forEach(msg => {
                    if (msg.role && msg.text !== undefined) {
                        addMessage(msg.text || '', msg.role === 'user', msg.imagePreview || null, false);
                    }
                });
                scrollToBottom();
            } else {
                addMessage('👋 Привет! Я AI-ассистент. Задавайте вопросы, прикрепляйте изображения, используйте веб-поиск и режим рассуждений.', false);
            }
        } catch (e) {
            console.warn('Не удалось загрузить историю', e);
            addMessage('👋 Привет! Я AI-ассистент. Задавайте вопросы, прикрепляйте изображения, используйте веб-поиск и режим рассуждений.', false);
        }
    }

    function saveHistory() {
        const messages = DOM.messages.querySelectorAll('.message:not(.status):not(.error)');
        const history = [];
        messages.forEach(msg => {
            const isUser = msg.classList.contains('user');
            const contentDiv = msg.querySelector('.content');
            if (!contentDiv) return;
            let text = '';
            const p = contentDiv.querySelector('p');
            if (p) text = p.textContent.trim();
            const md = contentDiv.querySelector('.markdown-body');
            if (md) text = md.textContent.trim();
            const img = contentDiv.querySelector('img');
            const imagePreview = img ? img.src : null;
            if (text || imagePreview) {
                history.push({ role: isUser ? 'user' : 'assistant', text, imagePreview });
            }
        });
        // Ограничиваем количество хранимых записей (последние MAX_HISTORY_ITEMS)
        const limitedHistory = history.slice(-CONFIG.MAX_HISTORY_ITEMS);
        try {
            localStorage.setItem(CONFIG.HISTORY_KEY, JSON.stringify(limitedHistory));
        } catch (e) {
            console.warn('Не удалось сохранить историю', e);
            // Если переполнение, попробуем урезать ещё сильнее
            try {
                const smaller = history.slice(-Math.floor(CONFIG.MAX_HISTORY_ITEMS / 2));
                localStorage.setItem(CONFIG.HISTORY_KEY, JSON.stringify(smaller));
            } catch (e2) {
                console.warn('Не удалось сохранить даже урезанную историю', e2);
            }
        }
    }

    // ===== Добавление сообщения =====
    function addMessage(text, isUser, imagePreview = null, save = true) {
        const div = document.createElement('div');
        div.className = `message ${isUser ? 'user' : 'assistant'} animate-fade`;

        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.textContent = isUser ? '👤' : '🤖';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'content';

        if (imagePreview) {
            const img = document.createElement('img');
            img.src = imagePreview;
            img.alt = 'Вложение';
            img.style.maxWidth = '200px';
            img.style.borderRadius = '8px';
            img.style.marginBottom = '6px';
            img.style.cursor = 'pointer';
            img.addEventListener('click', () => window.open(imagePreview, '_blank'));
            contentDiv.appendChild(img);
        }

        const p = document.createElement('p');
        p.textContent = text || (isUser ? '📎 Вложение' : '');
        contentDiv.appendChild(p);

        if (!isUser && text) {
            const html = renderMarkdown(text);
            const wrapper = document.createElement('div');
            wrapper.className = 'markdown-body';
            wrapper.innerHTML = html;
            enhanceCodeBlocks(wrapper);
            p.replaceWith(wrapper);
        }

        const meta = document.createElement('div');
        meta.className = 'meta';
        const time = document.createElement('span');
        time.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        meta.appendChild(time);
        contentDiv.appendChild(meta);

        div.appendChild(avatar);
        div.appendChild(contentDiv);
        DOM.messages.appendChild(div);

        if (save) saveHistory();
        scrollToBottom();
        return div;
    }

    // ===== Markdown и подсветка =====
    function renderMarkdown(text) {
        if (!text) return '';
        try {
            let html = marked.parse(text);
            const reasoningRegex = /💭\s*РАССУЖДЕНИЕ:\s*([\s\S]*?)\s*---/gi;
            if (reasoningRegex.test(html)) {
                reasoningRegex.lastIndex = 0;
                html = html.replace(reasoningRegex, (match, content) => {
                    return `<div class="reasoning-block"><strong>💭 Рассуждение:</strong><br>${marked.parse(content)}</div>`;
                });
            }
            return DOMPurify.sanitize(html);
        } catch (e) {
            return text;
        }
    }

    // ===== Универсальная функция копирования с fallback =====
    function copyToClipboard(text) {
        return new Promise((resolve, reject) => {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(text)
                    .then(resolve)
                    .catch(reject);
            } else {
                // Fallback через textarea
                const textarea = document.createElement('textarea');
                textarea.value = text;
                textarea.style.position = 'fixed';
                textarea.style.opacity = '0';
                textarea.style.pointerEvents = 'none';
                document.body.appendChild(textarea);
                textarea.select();
                try {
                    const success = document.execCommand('copy');
                    document.body.removeChild(textarea);
                    if (success) resolve();
                    else reject(new Error('execCommand failed'));
                } catch (e) {
                    document.body.removeChild(textarea);
                    reject(e);
                }
            }
        });
    }

    function enhanceCodeBlocks(container) {
        container.querySelectorAll('pre code').forEach(block => {
            try {
                hljs.highlightElement(block);
            } catch (e) {
                console.warn('Ошибка подсветки кода', e);
            }
        });
        container.querySelectorAll('pre').forEach(pre => {
            if (pre.querySelector('.copy-code-btn')) return;
            const btn = document.createElement('button');
            btn.textContent = '📋 Копировать';
            btn.className = 'copy-code-btn';
            btn.onclick = (e) => {
                e.stopPropagation();
                const code = pre.querySelector('code');
                if (code) {
                    copyToClipboard(code.textContent)
                        .then(() => {
                            btn.textContent = '✅ Скопировано';
                            setTimeout(() => btn.textContent = '📋 Копировать', 2000);
                        })
                        .catch(() => {
                            showToast('Не удалось скопировать', 'error');
                        });
                }
            };
            pre.appendChild(btn);
        });
        container.querySelectorAll('img').forEach(img => {
            if (img.closest('.message')) {
                img.style.cursor = 'pointer';
                img.addEventListener('click', () => window.open(img.src, '_blank'));
            }
        });
    }

    // ===== Индикатор печати =====
    function showTyping(text = 'Ассистент печатает') {
        removeTyping();
        const div = document.createElement('div');
        div.className = 'message assistant typing-indicator';
        div.id = 'typingIndicator';
        div.innerHTML = `
            <div class="avatar">🤖</div>
            <div class="content">
                <span>${text}</span>
                <span class="dot"></span><span class="dot"></span><span class="dot"></span>
            </div>
        `;
        DOM.messages.appendChild(div);
        scrollToBottom();
    }

    function removeTyping() {
        const el = document.getElementById('typingIndicator');
        if (el) el.remove();
    }

    function scrollToBottom() {
        DOM.messages.scrollTop = DOM.messages.scrollHeight;
    }

    // ===== Сжатие изображений =====
    function compressImage(dataUrl, maxWidth = CONFIG.COMPRESS_IMAGE_MAX_WIDTH, quality = CONFIG.COMPRESS_IMAGE_QUALITY) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                let width = img.width, height = img.height;
                if (width > maxWidth || height > maxWidth) {
                    const ratio = Math.min(maxWidth / width, maxWidth / height);
                    width *= ratio;
                    height *= ratio;
                }
                canvas.width = width;
                canvas.height = height;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, width, height);
                resolve(canvas.toDataURL('image/jpeg', quality));
            };
            img.onerror = reject;
            img.src = dataUrl;
        });
    }

    // ===== Превью файла =====
    function showFilePreview(file, type) {
        const reader = new FileReader();
        reader.onload = async (e) => {
            let previewData = e.target.result;
            let objectUrl = null;
            if (type.startsWith('image/')) {
                try {
                    previewData = await compressImage(previewData);
                } catch (err) {
                    console.warn('Сжатие не удалось, используется оригинал', err);
                }
                objectUrl = previewData;
            } else {
                objectUrl = URL.createObjectURL(file);
            }
            state.pendingFile = { file, type, objectUrl, dataUrl: previewData };
            DOM.filePreview.style.display = 'flex';
            DOM.filePreview.innerHTML = `
                ${type.startsWith('image/') ? `<img src="${previewData}" alt="preview">` : '🎵'}
                <span style="flex:1;font-size:13px;">${file.name} (${(file.size/1024).toFixed(1)} KB)</span>
                <span class="remove-file" id="removeFileBtn">✕</span>
            `;
            document.getElementById('removeFileBtn').addEventListener('click', clearFilePreview);
            updateSendButton();
        };
        reader.readAsDataURL(file);
    }

    function clearFilePreview() {
        if (state.pendingFile && state.pendingFile.objectUrl && state.pendingFile.objectUrl.startsWith('blob:')) {
            URL.revokeObjectURL(state.pendingFile.objectUrl);
        }
        state.pendingFile = null;
        DOM.filePreview.style.display = 'none';
        DOM.filePreview.innerHTML = '';
        updateSendButton();
    }

    // ===== Аудиозапись =====
    async function startRecording() {
        if (state.isRecording) return;
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            state.mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
            state.audioChunks = [];
            state.mediaRecorder.ondataavailable = e => state.audioChunks.push(e.data);
            state.mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(state.audioChunks, { type: 'audio/webm' });
                if (audioBlob.size > CONFIG.MAX_AUDIO_SIZE) {
                    showToast('Аудио слишком большое (макс 2 МБ)', 'error');
                    stream.getTracks().forEach(t => t.stop());
                    state.isRecording = false;
                    document.getElementById('recordIndicator')?.remove();
                    return;
                }
                const file = new File([audioBlob], 'voice.webm', { type: 'audio/webm' });
                showFilePreview(file, 'audio/webm');
                stream.getTracks().forEach(t => t.stop());
                state.isRecording = false;
                document.getElementById('recordIndicator')?.remove();
                updateSendButton();
            };
            state.mediaRecorder.start();
            state.isRecording = true;
            const indicator = document.createElement('div');
            indicator.id = 'recordIndicator';
            indicator.textContent = '⏺ Запись... (нажмите для остановки)';
            indicator.style.cssText = 'position:fixed; bottom:80px; left:50%; transform:translateX(-50%); background:#c62828; color:#fff; padding:8px 16px; border-radius:60px; z-index:1000; cursor:pointer;';
            indicator.onclick = () => { if (state.mediaRecorder?.state === 'recording') state.mediaRecorder.stop(); };
            document.body.appendChild(indicator);
        } catch (err) {
            showToast('Нет доступа к микрофону', 'error');
        }
    }

    // ===== Отправка сообщения (основная) =====
    async function sendMessage() {
        const text = DOM.input.value.trim();
        const hasFile = state.pendingFile !== null;
        if (!text && !hasFile) {
            showToast('Введите сообщение или прикрепите файл', 'warning');
            return;
        }
        if (state.isProcessing) return;

        let userImagePreview = null;
        if (state.pendingFile && state.pendingFile.type.startsWith('image/')) {
            userImagePreview = state.pendingFile.dataUrl || state.pendingFile.objectUrl;
        }
        addMessage(text || '📎 Вложение', true, userImagePreview, true);

        DOM.input.value = '';
        DOM.input.style.height = 'auto';
        const fileToSend = state.pendingFile;
        clearFilePreview();

        state.isProcessing = true;
        DOM.sendBtn.disabled = true;
        DOM.stopBtn.style.display = 'flex';
        showTyping('Ассистент думает...');

        const webSearch = DOM.webSearch?.checked || false;
        const reasoning = DOM.reasoning?.checked || false;
        const url = DOM.urlInput?.value.trim() || undefined;

        let imageBase64 = null, imageMime = null;
        if (fileToSend && fileToSend.type.startsWith('image/')) {
            imageBase64 = fileToSend.dataUrl.split(',')[1] || '';
            imageMime = fileToSend.type;
        }

        const abortController = new AbortController();
        state.abortController = abortController;

        try {
            const payload = {
                message: text,
                stream: true,
                reasoning,
                web_search: webSearch,
                url_to_fetch: url,
                image_base64: imageBase64,
                image_mime: imageMime,
            };

            const response = await fetch(CONFIG.API_CHAT, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: abortController.signal,
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(`Ошибка сервера: ${response.status} - ${errText}`);
            }

            const reader = response.body.getReader();
            state.currentReader = reader;
            const decoder = new TextDecoder('utf-8');
            let buffer = '';
            let assistantMessageDiv = null;
            let accumulatedText = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop() || '';

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        const dataStr = line.slice(6).trim();
                        if (dataStr === '[DONE]') {
                            removeTyping();
                            if (assistantMessageDiv) {
                                const contentDiv = assistantMessageDiv.querySelector('.content');
                                const p = contentDiv.querySelector('p');
                                if (p) p.textContent = accumulatedText;
                                const markdownWrapper = document.createElement('div');
                                markdownWrapper.className = 'markdown-body';
                                markdownWrapper.innerHTML = renderMarkdown(accumulatedText);
                                enhanceCodeBlocks(markdownWrapper);
                                if (p) p.replaceWith(markdownWrapper);
                            }
                            state.isProcessing = false;
                            DOM.sendBtn.disabled = false;
                            DOM.stopBtn.style.display = 'none';
                            saveHistory();
                            return;
                        }

                        try {
                            const data = JSON.parse(dataStr);
                            if (data.token !== undefined) {
                                if (!assistantMessageDiv) {
                                    removeTyping();
                                    assistantMessageDiv = addMessage('', false, null, false);
                                    const contentDiv = assistantMessageDiv.querySelector('.content');
                                    const p = document.createElement('p');
                                    contentDiv.prepend(p);
                                }
                                accumulatedText += data.token;
                                const p = assistantMessageDiv.querySelector('.content p');
                                if (p) p.textContent = accumulatedText;
                                scrollToBottom();
                            } else if (data.status) {
                                const typing = document.getElementById('typingIndicator');
                                if (typing) {
                                    const span = typing.querySelector('.content span:first-child');
                                    if (span) span.textContent = data.text || data.status;
                                } else {
                                    showTyping(data.text || data.status);
                                }
                            } else if (data.error) {
                                removeTyping();
                                addMessage(`❌ Ошибка: ${data.error}`, false, null, true);
                                state.isProcessing = false;
                                DOM.sendBtn.disabled = false;
                                DOM.stopBtn.style.display = 'none';
                                return;
                            }
                        } catch (e) {
                            console.warn('Ошибка парсинга JSON:', dataStr, e);
                        }
                    }
                }
            }
        } catch (error) {
            if (error.name === 'AbortError') {
                showToast('Генерация остановлена', 'info');
                if (state.currentReader) {
                    try { await state.currentReader.cancel(); } catch (e) {}
                }
                removeTyping();
                addMessage('⏹️ Генерация прервана пользователем.', false, null, true);
            } else {
                console.error('Ошибка:', error);
                removeTyping();
                addMessage(`❌ Ошибка: ${error.message}`, false, null, true);
                showToast(error.message, 'error');
            }
        } finally {
            if (state.currentReader) {
                try { state.currentReader.releaseLock(); } catch (e) {}
                state.currentReader = null;
            }
            state.isProcessing = false;
            DOM.sendBtn.disabled = false;
            DOM.stopBtn.style.display = 'none';
            state.abortController = null;
            DOM.input.focus();
        }
    }

    // ===== Остановка генерации =====
    function stopGeneration() {
        if (state.abortController) {
            state.abortController.abort();
            state.abortController = null;
        }
    }

    // ===== Исследовательский режим =====
    async function sendResearchQuery(query) {
        if (state.isProcessing) return;
        if (!query.trim()) {
            showToast('Введите вопрос для исследования', 'warning');
            return;
        }
        state.isProcessing = true;
        DOM.researchBtn.disabled = true;
        addMessage(query, true, null, true);
        showTyping('🔬 Формулирую гипотезы и проверяю факты...');

        try {
            const response = await fetch(CONFIG.API_RESEARCH, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ goal: query })
            });
            const data = await response.json();
            removeTyping();
            if (response.ok) {
                const confidence = (data.confidence * 100).toFixed(0);
                let text = `🔬 **Исследование** | Уверенность: ${confidence}%\n\n`;
                if (data.hypotheses && data.hypotheses.length) {
                    text += '**Гипотезы:**\n' + data.hypotheses.map(h => `- ${h}`).join('\n') + '\n\n';
                }
                text += `**Вывод:**\n${data.answer || 'Нет ответа'}`;
                if (data.evidence && data.evidence.length) {
                    text += '\n\n**Извлечённые факты:**\n' + data.evidence.map(e => {
                        return `- ${e.extracted_facts || e.web_evidence?.slice(0, 150) || ''}`;
                    }).join('\n');
                }
                addMessage(text, false, null, true);
            } else {
                addMessage(`❌ Ошибка исследования: ${data.error || 'Неизвестная ошибка'}`, false, null, true);
                showToast(data.error || 'Ошибка исследования', 'error');
            }
        } catch (err) {
            removeTyping();
            addMessage(`❌ Ошибка сети: ${err.message}`, false, null, true);
            showToast(err.message, 'error');
        } finally {
            state.isProcessing = false;
            DOM.researchBtn.disabled = false;
        }
    }

    // ===== Генерация изображения =====
    async function generateImage() {
        const prompt = DOM.input.value.trim();
        if (!prompt) {
            showToast('Введите описание для генерации', 'warning');
            return;
        }
        if (state.isProcessing) return;
        state.isProcessing = true;
        DOM.imageGenBtn.disabled = true;

        addMessage(prompt, true, null, true);
        showTyping('🎨 Генерирую изображение...');

        try {
            let enhancedPrompt = prompt;
            try {
                const enhanceRes = await fetch(CONFIG.API_ENHANCE, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt })
                });
                if (enhanceRes.ok) {
                    const enhanceData = await enhanceRes.json();
                    if (enhanceData.enhanced) enhancedPrompt = enhanceData.enhanced;
                }
            } catch (e) {
                console.warn('Не удалось улучшить промпт', e);
            }

            const genRes = await fetch(CONFIG.API_IMAGE, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: enhancedPrompt })
            });
            const data = await genRes.json();
            removeTyping();
            if (genRes.ok && data.image_base64) {
                const imgMarkdown = `![generated](${data.image_base64})`;
                addMessage(`🎨 *Сгенерировано по запросу:*\n> ${prompt}\n\n${imgMarkdown}`, false, null, true);
            } else {
                addMessage(`❌ Ошибка генерации: ${data.error || 'Неизвестная ошибка'}`, false, null, true);
                showToast(data.error || 'Ошибка генерации', 'error');
            }
        } catch (err) {
            removeTyping();
            addMessage(`❌ Ошибка сети: ${err.message}`, false, null, true);
            showToast(err.message, 'error');
        } finally {
            state.isProcessing = false;
            DOM.imageGenBtn.disabled = false;
            DOM.input.value = '';
        }
    }

    // ===== Обновление кнопки отправки =====
    function updateSendButton() {
        const hasText = DOM.input.value.trim() !== '';
        const hasFile = state.pendingFile !== null;
        DOM.sendBtn.style.display = (hasText || hasFile) ? 'flex' : 'none';
    }

    // ===== Drag-and-drop для файлов =====
    function setupDragAndDrop() {
        let dragCounter = 0;
        DOM.inputArea.addEventListener('dragenter', (e) => {
            e.preventDefault();
            dragCounter++;
            DOM.inputArea.classList.add('dragover');
        });
        DOM.inputArea.addEventListener('dragover', (e) => e.preventDefault());
        DOM.inputArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            dragCounter--;
            if (dragCounter === 0) {
                DOM.inputArea.classList.remove('dragover');
            }
        });
        DOM.inputArea.addEventListener('drop', (e) => {
            e.preventDefault();
            dragCounter = 0;
            DOM.inputArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                const file = files[0];
                if (file.type.startsWith('image/')) {
                    if (file.size > CONFIG.MAX_IMAGE_SIZE) {
                        showToast('Изображение слишком большое (макс 10 МБ)', 'error');
                        return;
                    }
                    showFilePreview(file, file.type);
                } else {
                    showToast('Поддерживаются только изображения', 'warning');
                }
            }
        });
    }

    // ===== Инициализация событий =====
    function init() {
        // Загрузка настроек
        loadSettings();

        // Ввод текста
        DOM.input.addEventListener('input', () => {
            DOM.input.style.height = 'auto';
            DOM.input.style.height = Math.min(DOM.input.scrollHeight, 150) + 'px';
            updateSendButton();
        });

        DOM.input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        DOM.sendBtn.addEventListener('click', sendMessage);
        DOM.stopBtn.addEventListener('click', stopGeneration);

        // Прикрепление изображения
        DOM.attachBtn.addEventListener('click', () => DOM.imageInput.click());
        DOM.imageInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file && file.type.startsWith('image/')) {
                if (file.size > CONFIG.MAX_IMAGE_SIZE) {
                    showToast('Изображение слишком большое (макс 10 МБ)', 'error');
                    return;
                }
                showFilePreview(file, file.type);
                updateSendButton();
            }
            DOM.imageInput.value = '';
        });

        // Аудиозапись
        DOM.recordBtn.addEventListener('click', startRecording);

        // Исследование и генерация
        DOM.researchBtn.addEventListener('click', () => {
            const query = DOM.input.value.trim();
            sendResearchQuery(query);
            DOM.input.value = '';
        });
        DOM.imageGenBtn.addEventListener('click', generateImage);

        // Переключение расширенных настроек (мобильные)
        if (DOM.settingsToggle && DOM.extendedSettings) {
            DOM.settingsToggle.addEventListener('click', () => {
                DOM.extendedSettings.classList.toggle('open');
            });
        }

        // Сохранение настроек при изменении
        if (DOM.webSearch) {
            DOM.webSearch.addEventListener('change', saveSettings);
        }
        if (DOM.reasoning) {
            DOM.reasoning.addEventListener('change', saveSettings);
        }
        if (DOM.urlInput) {
            DOM.urlInput.addEventListener('input', saveSettings);
            DOM.urlInput.addEventListener('blur', saveSettings);
        }

        // Drag-and-drop
        setupDragAndDrop();

        // Загрузка истории
        loadHistory();

        // Периодическое сохранение
        setInterval(saveHistory, 30000);

        // Сохранение перед закрытием вкладки
        window.addEventListener('beforeunload', () => {
            saveHistory();
            saveSettings();
        });

        // Адаптация для мобильных – скрываем клавиатуру при отправке
        DOM.sendBtn.addEventListener('touchstart', () => {
            if (!state.isProcessing) {
                setTimeout(() => {
                    if (window.innerWidth < 768) {
                        DOM.input.blur();
                    }
                }, 100);
            }
        });

        // Прокрутка к полю ввода при фокусе
        DOM.input.addEventListener('focus', () => {
            setTimeout(() => {
                DOM.messages.scrollTop = DOM.messages.scrollHeight;
                DOM.input.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }, 300);
        });

        updateSendButton();
        console.log('✅ AI Assistant инициализирован');
    }

    // Запуск при загрузке DOM
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }

})();