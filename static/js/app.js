document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const validationAlert = document.getElementById("validationAlert");
    const pipelinePreview = document.getElementById("pipelinePreview");
    const imgOriginal = document.getElementById("imgOriginal");
    const imgSegmented = document.getElementById("imgSegmented");
    const imgHeatmap = document.getElementById("imgHeatmap");
    const emptyState = document.getElementById("emptyState");
    const resultsCard = document.getElementById("resultsCard");
    const predictedClass = document.getElementById("predictedClass");
    const verificationStatus = document.getElementById("verificationStatus");
    const confidenceScore = document.getElementById("confidenceScore");
    const top5List = document.getElementById("top5List");
    const botanicalTraits = document.getElementById("botanicalTraits");
    const btnExportPDF = document.getElementById("btnExportPDF");
    const btnSaveImage = document.getElementById("btnSaveImage");
    const chatBox = document.getElementById("chatBox");
    const chatInput = document.getElementById("chatInput");
    const btnSendChat = document.getElementById("btnSendChat");
    const btnVoiceInput = document.getElementById("btnVoiceInput");
    const langSelect = document.getElementById("langSelect");
    const chatModeBadge = document.getElementById("chatModeBadge");

    let currentPredictionData = null;

    // File Upload Trigger
    dropZone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Drag & Drop
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    async function handleFileUpload(file) {
        // Reset UI
        validationAlert.classList.add("hidden");
        pipelinePreview.classList.add("hidden");
        resultsCard.classList.add("hidden");
        emptyState.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                body: formData
            });

            const data = await res.json();

            if (!data.success) {
                // Validation error or non-leaf rejection
                validationAlert.className = "alert-box error";
                validationAlert.innerHTML = `<strong>⚠️ Image Rejected (Module 1):</strong> ${data.reason}`;
                validationAlert.classList.remove("hidden");
                return;
            }

            currentPredictionData = data;

            // Update Image Previews & Dynamic Pipeline Labels
            imgOriginal.src = data.images.original;
            imgSegmented.src = data.images.segmented;
            imgHeatmap.src = data.images.heatmap;

            const labelSegmented = document.getElementById("labelSegmented");
            const labelHeatmap = document.getElementById("labelHeatmap");

            if (data.used_vit) {
                if (labelSegmented) labelSegmented.textContent = "Unsegmented Global Frame";
                if (labelHeatmap) labelHeatmap.textContent = "ViT Self-Attention Map";
            } else {
                if (labelSegmented) labelSegmented.textContent = "10-20% Natural BG Crop";
                if (labelHeatmap) labelHeatmap.textContent = "ConvNeXt Feature Saliency Map";
            }

            pipelinePreview.classList.remove("hidden");

            // Update Results Card
            predictedClass.textContent = data.predicted_class;
            confidenceScore.textContent = `${data.confidence.toFixed(1)}%`;
            verificationStatus.textContent = data.verification_status;

            const modelUsedBadge = document.getElementById("modelUsedBadge");
            if (modelUsedBadge && data.model_used) {
                modelUsedBadge.innerHTML = `<i class="fa-solid fa-microchip"></i> Model: ${data.model_used}`;
            }

            // Render Top-5 Breakdown
            top5List.innerHTML = "";
            data.top5.forEach((item, idx) => {
                const row = document.createElement("div");
                row.className = "top5-item";
                row.innerHTML = `<span>${idx + 1}. ${item.display_name}</span> <strong>${item.confidence.toFixed(1)}%</strong>`;
                top5List.appendChild(row);
            });

            // Render Botanical Characteristics
            botanicalTraits.innerHTML = "";
            data.botanical_traits.forEach(trait => {
                const li = document.createElement("li");
                li.textContent = trait;
                botanicalTraits.appendChild(li);
            });

            emptyState.classList.add("hidden");
            resultsCard.classList.remove("hidden");

            // Update Chat Mode Badge
            chatModeBadge.innerHTML = `<i class="fa-solid fa-leaf"></i> Mode: Plant Specific (${data.predicted_class}) [${data.model_used || 'Classifier'}]`;

            appendChatMessage("bot", `Identified **${data.predicted_class}** (${data.confidence.toFixed(1)}% confidence using **${data.model_used || 'Classifier'}**). You can now ask questions about this plant, or type any symptom query.`);

        } catch (err) {
            console.error("Upload error:", err);
            validationAlert.className = "alert-box error";
            validationAlert.innerHTML = "<strong>Error:</strong> Failed to process image. Please check server logs.";
            validationAlert.classList.remove("hidden");
        }
    }

    // PDF Export Button
    btnExportPDF.addEventListener("click", async () => {
        if (!currentPredictionData) return;

        btnExportPDF.disabled = true;
        btnExportPDF.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating PDF...';

        try {
            const res = await fetch("/api/export-pdf", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(currentPredictionData)
            });

            const data = await res.json();
            if (data.download_url) {
                window.location.href = data.download_url;
            }
        } catch (err) {
            alert("Error downloading PDF report.");
        } finally {
            btnExportPDF.disabled = false;
            btnExportPDF.innerHTML = '<i class="fa-solid fa-file-pdf"></i> Download PDF Monograph';
        }
    });

    // Save Image Button (html2canvas)
    btnSaveImage.addEventListener("click", () => {
        const cardElem = document.getElementById("exportableCard");
        html2canvas(cardElem).then(canvas => {
            const link = document.createElement("a");
            link.download = `AyurVision_${currentPredictionData ? currentPredictionData.predicted_class.replace(/ /g, "_") : "Leaf"}.png`;
            link.href = canvas.toDataURL();
            link.click();
        });
    });

    // Chat Interface Logic
    btnSendChat.addEventListener("click", sendChatMessage);
    chatInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") sendChatMessage();
    });

    async function sendChatMessage() {
        const query = chatInput.value.trim();
        if (!query) return;

        appendChatMessage("user", query);
        chatInput.value = "";

        const selectedLang = langSelect.value;
        const activePlant = currentPredictionData ? currentPredictionData.predicted_class : null;

        // Display Thinking / Typing Indicator
        const typingDiv = document.createElement("div");
        typingDiv.className = "chat-message bot-message typing-indicator";
        typingDiv.innerHTML = `
            <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="msg-content"><em><i class="fa-solid fa-spinner fa-spin"></i> Thinking...</em></div>
        `;
        chatBox.appendChild(typingDiv);
        chatBox.scrollTop = chatBox.scrollHeight;

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    message: query,
                    query: query,
                    plant_name: activePlant,
                    language: selectedLang,
                    stream: true,
                    prediction_id: currentPredictionData ? currentPredictionData.prediction_id : 0
                })
            });

            if (!res.ok) {
                if (typingDiv.parentNode) typingDiv.parentNode.removeChild(typingDiv);
                let errMsg = "Chat is temporarily unavailable.";
                try {
                    const errJson = await res.json();
                    errMsg = errJson.message || errMsg;
                } catch (_) {}
                appendChatMessage("bot", `<i class="fa-solid fa-triangle-exclamation"></i> ${errMsg}`);
                return;
            }

            // Remove typing indicator and append bot streaming bubble
            if (typingDiv.parentNode) typingDiv.parentNode.removeChild(typingDiv);

            const botMsgDiv = document.createElement("div");
            botMsgDiv.className = "chat-message bot-message";
            botMsgDiv.innerHTML = `
                <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
                <div class="msg-content"></div>
            `;
            chatBox.appendChild(botMsgDiv);
            const contentDiv = botMsgDiv.querySelector(".msg-content");

            const reader = res.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let accumulatedText = "";
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n\n");
                buffer = lines.pop(); // keep partial line in buffer

                for (const line of lines) {
                    const trimmedLine = line.trim();
                    if (trimmedLine.startsWith("data: ")) {
                        try {
                            const jsonStr = trimmedLine.slice(6);
                            const parsed = JSON.parse(jsonStr);

                            if (parsed.mode && chatModeBadge) {
                                if (parsed.mode === "GENERAL") {
                                    chatModeBadge.innerHTML = `<i class="fa-solid fa-comments"></i> Mode: GENERAL (Garden Guide)`;
                                } else if (parsed.mode === "HEALTH_QUERY") {
                                    chatModeBadge.innerHTML = `<i class="fa-solid fa-stethoscope"></i> Mode: HEALTH_QUERY (Grounded RAG)`;
                                }
                            }

                            if (parsed.error) {
                                contentDiv.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${parsed.message || "Error occurred."}`;
                                return;
                            }

                            if (parsed.chunk) {
                                accumulatedText += parsed.chunk;
                                contentDiv.innerText = accumulatedText;
                                chatBox.scrollTop = chatBox.scrollHeight;
                            }
                        } catch (e) {
                            console.warn("Parse stream error:", e);
                        }
                    }
                }
            }

            if (!accumulatedText.trim()) {
                contentDiv.innerText = accumulatedText || "No response received.";
            }

        } catch (err) {
            if (typingDiv.parentNode) typingDiv.parentNode.removeChild(typingDiv);
            appendChatMessage("bot", "Sorry, an error occurred while connecting to the chat service.");
        }
    }

    // Speech-to-Text (STT) Voice Input Logic
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (SpeechRecognition && btnVoiceInput) {
        const recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;

        const langMap = {
            "en": "en-US",
            "hi": "hi-IN",
            "mr": "mr-IN",
            "kn": "kn-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "ml": "ml-IN",
            "gu": "gu-IN",
            "bn": "bn-IN"
        };

        btnVoiceInput.addEventListener("click", () => {
            if (btnVoiceInput.classList.contains("listening")) {
                recognition.stop();
                return;
            }

            const selectedLang = langSelect.value;
            recognition.lang = langMap[selectedLang] || "en-US";

            try {
                recognition.start();
                btnVoiceInput.classList.add("listening");
                btnVoiceInput.innerHTML = '<i class="fa-solid fa-microphone-slash"></i>';
                chatInput.placeholder = "🎙️ Listening... Speak now in your selected language...";
            } catch (err) {
                console.error("Speech recognition start error:", err);
            }
        });

        recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            chatInput.value = transcript;
            btnVoiceInput.classList.remove("listening");
            btnVoiceInput.innerHTML = '<i class="fa-solid fa-microphone"></i>';
            chatInput.placeholder = "Ask a symptom query or plant question in your selected language...";
        };

        recognition.onerror = (event) => {
            console.warn("Speech recognition error:", event.error);
            btnVoiceInput.classList.remove("listening");
            btnVoiceInput.innerHTML = '<i class="fa-solid fa-microphone"></i>';
            chatInput.placeholder = "Voice recognition failed. Please try again or type...";
        };

        recognition.onend = () => {
            btnVoiceInput.classList.remove("listening");
            btnVoiceInput.innerHTML = '<i class="fa-solid fa-microphone"></i>';
            chatInput.placeholder = "Ask a symptom query or plant question in your selected language...";
        };
    } else if (btnVoiceInput) {
        btnVoiceInput.style.display = "none";
    }

    function appendChatMessage(sender, text) {
        const msgDiv = document.createElement("div");
        msgDiv.className = `chat-message ${sender}-message`;
        msgDiv.innerHTML = `
            <div class="msg-avatar"><i class="fa-solid ${sender === 'bot' ? 'fa-robot' : 'fa-user'}"></i></div>
            <div class="msg-content">${text}</div>
        `;
        chatBox.appendChild(msgDiv);
        chatBox.scrollTop = chatBox.scrollHeight;
    }
});
