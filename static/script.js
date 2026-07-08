// script.js — AI-чат с поддержкой вложений, аудио, Markdown, исследованием, генерацией изображений

document.addEventListener('DOMContentLoaded', () => {
    // DOM элементы
    const messagesContainer = document.getElementById('messagesContainer');
    const messageInput = document.getElementById('messageInput');
    const sendBtn = document.getElementById('sendBtn');
    const webSearchCheck = document.getElementById('webSearchCheck');
    const reasoningCheck = document.getElementById('reasoningCheck');
    const urlInput = document.getElementById('urlInput');
    const attachImageBtn = document.getElementById('attachImageBtn');
    const imageInput = document.getElementById('imageInput');
    const recordAudioBtn = document.getElementById('recordAudioBtn');
    const filePreview = document.getElementById('filePreview');
    const researchBtn = document.getElementById('researchBtn');
    const imageGenBtn = document.getElementById('imageGenBtn');
    const settingsToggle = document.getElementById('settingsToggle');
    const extendedSettings = document.getElementById('extendedSettings');

    // Проверка наличия всех критических элементов
    if (!messagesContainer || !messageInput || !sendBtn) {
        console.error('Критические элементы DOM не найдены!');
        return;
    }

    let isProcessing = false;
    let pendingFile = null;          // { file, type, objectUrl, dataUrl }
    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;
    let currentStreamReader = null;

    // ===== Сохранение/восстановление истории =====
    function loadHistory() {
        try {
            const data = JSON.parse(localStorage.getItem('ai_chat_history') || '[]');
            if (data.length) {
                data.forEach(msg => {
                    const isUser = msg.role === 'user';
                    const content = msg.text || '';
                    const imagePreview = msg.imagePreview || null;
                    addMessage(content, isUser, imagePreview, false);
                });
                scrollToBottom();
            } else {
                // Приветственное сообщение
                addMessage(
                    '👋 Привет! Я AI-ассистент. Задавайте вопросы, прикрепляйте изображения, используйте веб-поиск и режим рассуждений.',
                    false, null, false
                );
            }
        } catch (e) {
            console.warn('Failed to load history', e);
        }
    }

    function saveHistory() {
        const messages = messagesContainer.querySelectorAll('.message:not(.status):not(.error)');
        const history = [];
        messages.forEach(msg => {
            const isUser = msg.classList.contains('user');
            const content = msg.querySelector('.content p')?.textContent || '';
            const img = msg.querySelector('.content img');
            const imagePreview = img ? img.src : null;
            if (content || imagePreview) {
                history.push({ role: isUser ? 'user' : 'assistant', text: content, imagePreview });
            }
        });
        try {
            localStorage.setItem('ai_chat_history', JSON.stringify(history));
        } catch (e) {}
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
            img.addEventListener('click', () => openImageModal(imagePreview));
            contentDiv.appendChild(img);
        }

        // Основной текстовый блок (всегда добавляем <p>)
        const p = document.createElement('p');
        p.textContent = text || (isUser ? '📎 Вложение' : '');
        contentDiv.appendChild(p);

        // Если это сообщение ассистента и есть текст, заменяем <p> на markdown-разметку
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
        messagesContainer.appendChild(div);

        if (save) {
            saveHistory();
        }
        scrollToBottom();
        return div;
    }

    // ===== Markdown и подсветка =====
    function renderMarkdown(text) {
        if (!text) return '';
        try {
            let html = marked.parse(text);
            // Обработка блока рассуждений (если есть)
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

    function enhanceCodeBlocks(container) {
        container.querySelectorAll('pre code').forEach(block => {
            try { hljs.highlightElement(block); } catch (e) {}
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
                    navigator.clipboard.writeText(code.textContent).then(() => {
                        btn.textContent = '✅ Скопировано';
                        setTimeout(() => btn.textContent = '📋 Копировать', 2000);
                    });
                }
            };
            pre.style.position = 'relative';
            pre.style.paddingTop = '32px';
            pre.appendChild(btn);
        });
        // Добавляем просмотр изображений
        container.querySelectorAll('img').forEach(img => {
            if (img.closest('.message')) {
                img.style.cursor = 'pointer';
                img.addEventListener('click', () => openImageModal(img.src));
            }
        });
    }

    function openImageModal(src) {
        window.open(src, '_blank');
    }

    // ===== Управление индикатором печати =====
    function showTyping(text = 'Ассистент печатает') {
        removeTyping();
        const div = document.createElement('div');
        div.className = 'message assistant typing-indicator';
        div.id = 'typingIndicator';
        div.innerHTML = `<div class="avatar">🤖</div>
                         <div class="content">
                            <span>${text}</span>
                            <span class="dot"></span><span class="dot"></span><span class="dot"></span>
                         </div>`;
        messagesContainer.appendChild(div);
        scrollToBottom();
    }

    function removeTyping() {
        const el = document.getElementById('typingIndicator');
        if (el) el.remove();
    }

    function scrollToBottom() {
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    // ===== Сжатие изображений =====
    function compressImage(dataUrl, maxWidth = 800, quality = 0.8) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                let width = img.width, height = img.height;
                if (width > maxWidth || height > maxWidth) {
                    if (width > height) {
                        height = height * (maxWidth / width);
                        width = maxWidth;
                    } else {
                        width = width * (maxWidth / height);
                        height = maxWidth;
                    }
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
                    console.warn('Compression failed, using original', err);
                }
                objectUrl = previewData; // dataURL
            } else {
                objectUrl = URL.createObjectURL(file);
            }
            pendingFile = { file, type, objectUrl, dataUrl: previewData };
            filePreview.style.display = 'flex';
            filePreview.innerHTML = `
                ${type.startsWith('image/') ? `<img src="${previewData}" alt="preview">` : '🎵'}
                <span style="flex:1;font-size:13px;">${file.name} (${(file.size/1024).toFixed(1)} KB)</span>
                <span class="remove-file" id="removeFileBtn">✕</span>
            `;
            document.getElementById('removeFileBtn').addEventListener('click', clearFilePreview);
        };
        reader.readAsDataURL(file);
    }

    function clearFilePreview() {
        if (pendingFile && pendingFile.objectUrl && pendingFile.objectUrl.startsWith('blob:')) {
            URL.revokeObjectURL(pendingFile.objectUrl);
        }
        pendingFile = null;
        filePreview.style.display = 'none';
        filePreview.innerHTML = '';
        updateSendButton();
    }

    // ===== Запись аудио =====
    async function startRecording() {
        if (isRecording) return;
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
            audioChunks = [];
            mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                if (audioBlob.size > 2 * 1024 * 1024) {
                    showToast('Аудио слишком большое (макс 2 МБ)', 'error');
                    stream.getTracks().forEach(t => t.stop());
                    isRecording = false;
                    return;
                }
                const file = new File([audioBlob], 'voice.webm', { type: 'audio/webm' });
                showFilePreview(file, 'audio/webm');
                stream.getTracks().forEach(t => t.stop());
                isRecording = false;
                document.getElementById('recordIndicator')?.remove();
                updateSendButton();
            };
            mediaRecorder.start();
            isRecording = true;
            const indicator = document.createElement('div');
            indicator.id = 'recordIndicator';
            indicator.textContent = '⏺ Запись... (нажмите для остановки)';
            indicator.style.cssText = 'position:fixed; bottom:80px; left:50%; transform:translateX(-50%); background:#c62828; color:#fff; padding:8px 16px; border-radius:60px; z-index:1000; cursor:pointer;';
            indicator.onclick = () => { if (mediaRecorder?.state === 'recording') mediaRecorder.stop(); };
            document.body.appendChild(indicator);
        } catch (err) {
            showToast('Нет доступа к микрофону', 'error');
        }
    }

    // ===== Отправка сообщения =====
    async function sendMessage() {
        const text = messageInput.value.trim();
        const hasFile = pendingFile !== null;
        if (!text && !hasFile) {
            showToast('Введите сообщение или прикрепите файл', 'warning');
            return;
        }
        if (isProcessing) return;

        // Показываем сообщение пользователя
        let userImagePreview = null;
        if (pendingFile && pendingFile.type.startsWith('image/')) {
            userImagePreview = pendingFile.dataUrl || pendingFile.objectUrl;
        }
        addMessage(text || '📎 Вложение', true, userImagePreview, true);

        // Очищаем поле и превью
        messageInput.value = '';
        messageInput.style.height = 'auto';
        const fileToSend = pendingFile;
        clearFilePreview();

        isProcessing = true;
        sendBtn.disabled = true;
        showTyping('Ассистент думает...');

        const webSearch = webSearchCheck ? webSearchCheck.checked : false;
        const reasoning = reasoningCheck ? reasoningCheck.checked : false;
        const url = urlInput ? urlInput.value.trim() : undefined;

        let imageBase64 = null;
        let imageMime = null;
        if (fileToSend && fileToSend.type.startsWith('image/')) {
            imageBase64 = fileToSend.dataUrl.split(',')[1] || '';
            imageMime = fileToSend.type;
        }

        try {
            const payload = {
                message: text,
                stream: true,
                reasoning: reasoning,
                web_search: webSearch,
                url_to_fetch: url,
                image_base64: imageBase64,
                image_mime: imageMime,
            };

            const response = await fetch('/ai/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(`Ошибка сервера: ${response.status} - ${errText}`);
            }

            const reader = response.body.getReader();
            currentStreamReader = reader;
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
                                // Обработка Markdown после завершения
                                const markdownWrapper = document.createElement('div');
                                markdownWrapper.className = 'markdown-body';
                                markdownWrapper.innerHTML = renderMarkdown(accumulatedText);
                                enhanceCodeBlocks(markdownWrapper);
                                if (p) p.replaceWith(markdownWrapper);
                            }
                            isProcessing = false;
                            sendBtn.disabled = false;
                            messageInput.focus();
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
                                isProcessing = false;
                                sendBtn.disabled = false;
                                return;
                            }
                        } catch (e) {
                            console.warn('JSON parse error:', dataStr, e);
                        }
                    }
                }
            }
        } catch (error) {
            console.error('Error:', error);
            removeTyping();
            addMessage(`❌ Ошибка: ${error.message}`, false, null, true);
        } finally {
            if (currentStreamReader) {
                try { currentStreamReader.releaseLock(); } catch (e) {}
                currentStreamReader = null;
            }
            isProcessing = false;
            sendBtn.disabled = false;
            messageInput.focus();
        }
    }

    // ===== Исследовательский режим =====
    async function sendResearchQuery(query) {
        if (isProcessing) return;
        if (!query.trim()) {
            showToast('Введите вопрос для исследования', 'warning');
            return;
        }
        isProcessing = true;
        researchBtn.disabled = true;
        addMessage(query, true, null, true);
        showTyping('🔬 Формулирую гипотезы и проверяю факты...');

        try {
            const response = await fetch('/ai/research', {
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
            }
        } catch (err) {
            removeTyping();
            addMessage(`❌ Ошибка сети: ${err.message}`, false, null, true);
        } finally {
            isProcessing = false;
            researchBtn.disabled = false;
        }
    }

    // ===== Генерация изображения =====
    async function generateImage() {
        const prompt = messageInput.value.trim();
        if (!prompt) {
            showToast('Введите описание для генерации', 'warning');
            return;
        }
        if (isProcessing) return;
        isProcessing = true;
        imageGenBtn.disabled = true;

        addMessage(prompt, true, null, true);
        showTyping('🎨 Генерирую изображение...');

        try {
            let enhancedPrompt = prompt;
            try {
                const enhanceRes = await fetch('/ai/enhance_prompt', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt })
                });
                if (enhanceRes.ok) {
                    const enhanceData = await enhanceRes.json();
                    if (enhanceData.enhanced) enhancedPrompt = enhanceData.enhanced;
                }
            } catch (e) {}

            const genRes = await fetch('/ai/generate_image', {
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
            }
        } catch (err) {
            removeTyping();
            addMessage(`❌ Ошибка сети: ${err.message}`, false, null, true);
        } finally {
            isProcessing = false;
            imageGenBtn.disabled = false;
            messageInput.value = '';
        }
    }

    // ===== Вспомогательные =====
    function showToast(message, type = 'info') {
        alert(message);
    }

    function updateSendButton() {
        const hasText = messageInput.value.trim() !== '';
        const hasFile = pendingFile !== null;
        sendBtn.style.display = (hasText || hasFile) ? 'flex' : 'none';
    }

    // ===== Инициализация =====
    messageInput.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = Math.min(messageInput.scrollHeight, 150) + 'px';
        updateSendButton();
    });

    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', sendMessage);
    attachImageBtn.addEventListener('click', () => imageInput.click());
    imageInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file && file.type.startsWith('image/')) {
            if (file.size > 10 * 1024 * 1024) {
                showToast('Изображение слишком большое (макс 10 МБ)', 'error');
                return;
            }
            showFilePreview(file, file.type);
            updateSendButton();
        }
        imageInput.value = '';
    });

    recordAudioBtn.addEventListener('click', startRecording);

    researchBtn.addEventListener('click', () => {
        const query = messageInput.value.trim();
        sendResearchQuery(query);
        messageInput.value = '';
    });

    imageGenBtn.addEventListener('click', generateImage);

    // Переключение расширенных настроек (только если элементы существуют)
    if (settingsToggle && extendedSettings) {
        settingsToggle.addEventListener('click', () => {
            extendedSettings.classList.toggle('open');
        });
    }

    // Восстанавливаем историю
    loadHistory();

    // Периодическое сохранение
    setInterval(saveHistory, 30000);

    // Адаптация для мобильных – скрываем клавиатуру при отправке
    sendBtn.addEventListener('touchstart', () => {
        if (!isProcessing) {
            setTimeout(() => {
                if (window.innerWidth < 768) {
                    messageInput.blur();
                }
            }, 100);
        }
    });

    // Прокрутка к полю ввода при фокусе
    messageInput.addEventListener('focus', () => {
        setTimeout(() => {
            messageInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 300);
    });

    // Обновляем кнопку отправки
    updateSendButton();
});