# 🌿 AyurVision AI

A web app that **identifies a medicinal plant from a leaf photo** and answers questions about it using a **retrieval-augmented (RAG) assistant** grounded in Ayurvedic reference books. Plant recognition uses fine-tuned **ConvNeXt-Tiny** and **ViT-Base** models; chat runs locally through **Ollama**.

> **Educational use only.** This is not medical advice. Consult a qualified physician before using any medicinal plant.

## Features

- **Leaf identification** for 30 species with a ConvNeXt-Tiny first pass and a ViT-Base fallback when confidence is low
- **Image checks first:** blur, size and colour quality, then leaf detection and segmentation
- **Prediction verification** with a confidence threshold, so weak predictions are flagged instead of presented as fact
- **RAG assistant:** sentence-transformer embeddings + ChromaDB over Ayurvedic reference books, answered by a local LLM
- **13 languages** including Hindi, Marathi, Tamil and Telugu
- **Safety layer** with a medical disclaimer, plus explainability notes and a downloadable **PDF monograph**
- **MCP server** that exposes the knowledge base as tools for MCP clients (see below)
- Runs fully on your own machine; no paid API needed

## How it works

```text
Leaf photo -> quality check -> leaf detection -> segmentation
           -> ConvNeXt-Tiny (ViT-Base if low confidence) -> verification
           -> Ayurvedic profile + RAG retrieval (ChromaDB) -> local LLM (Ollama)
           -> translation -> safety check -> answer / PDF report
```

## Model results

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| ConvNeXt-Tiny | 100% | 1.00 |
| ViT-Base | 100% | 1.00 |

Setup: 1,835 images, 30 species, stratified split of 1,284 train / 275 validation / 276 test, 15 epochs, ImageNet-pretrained weights. Confusion matrices are in [`results/`](results/).

**Read this number carefully.** The dataset is small (about 61 images per species), the leaves are already segmented on plain backgrounds, and a random split can place near-duplicate photos in both train and test. So 100% shows the models learned this dataset; it is **not** a claim about phone photos with natural backgrounds. A group-aware split and a separate real-world test set are the next steps.

<!-- Add after testing: "Real-world check: X of Y of my own phone photos identified correctly." -->

## Dataset

[Medicinal Leaf Dataset](https://data.mendeley.com/datasets/nnytj2v3n5) (Mendeley Data), segmented leaf images of 30 species. Check the licence on the dataset page and cite it if you reuse it.

## Setup

Requires Python 3.9+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/<your-username>/Ayurvision_AI.git
cd Ayurvision_AI
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
ollama pull llama3.2:1b
```

### 1. Get the trained models

Model files are too large for GitHub, so train them yourself in about 30 minutes on free Colab:

1. Download the dataset above and upload the zip to Google Drive.
2. Open [`AyurVision_Train_Models.ipynb`](AyurVision_Train_Models.ipynb) in Google Colab (T4 GPU) and run all cells.
3. Unzip the download and place the folders like this:

```text
trained_models/
├── convnext/
│   ├── class_names.json
│   └── checkpoints/best_convnext_model.pth
└── VITMODEL/
    ├── best_model_weights_new.pth
    └── class_mapping.json
```

Without these files the app cannot identify plants.

### 2. Add the reference books (for the chat)

Place your own PDF copies in `KnowledgeBase/` (for example the Ayurvedic Pharmacopoeia of India and WHO monographs). They are not included in this repo. They are indexed automatically at startup.

### 3. Run

```bash
set OLLAMA_MODEL=llama3.2:1b      # Mac/Linux: export OLLAMA_MODEL=llama3.2:1b
python app.py
```

Open http://localhost:5000. The terminal should print `Successfully loaded fine-tuned ConvNeXt model` and the same for ViT.

## Project structure

```text
app.py              Flask app and API routes
config.py           Paths, thresholds, languages
agents/             validation, detection, segmentation, verification,
                    translation, safety and explainability agents
models/classifier.py   ConvNeXt + ViT cascade
rag/                knowledge base, ingestion, retriever, vector DB, LLM prompts
services/           Ollama client and PDF report generator
static/, templates/ Front end
mcp_server.py       MCP server (plant and symptom lookup tools)
tests/              Pipeline and MCP server tests
.github/workflows/  GitHub Actions CI (runs the MCP tests)
```

## MCP server

`mcp_server.py` exposes the knowledge base through the **Model Context Protocol**, so MCP clients (Claude Desktop, IDE agents, custom agents) can query it without the web app.

| Tool | What it does |
|---|---|
| `list_plants` | Lists plants that have profiles |
| `get_plant_profile` | Rasa, guna, virya, vipaka, doshas, uses and formulations; unknown plants return `found: false` instead of a guess |
| `find_plants_for_symptom` | Ranked plants for a symptom query such as "skin rash" |

```bash
pip install "mcp>=1.2,<2"
python mcp_server.py
```

Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "ayurvision": {
      "command": "python",
      "args": ["F:/Resume projects/Ayurvision_AI-main/mcp_server.py"]
    }
  }
}
```

Tests start the server over stdio and call each tool like a real client: `python -m pytest tests/test_mcp_server.py`. GitHub Actions runs them on every push.

## Limitations

- Accuracy on real phone photos is not yet measured at scale.
- Only 30 species. Detailed Ayurvedic profiles exist for a few (such as Neem and Tulsi); other plants show a generic profile.
- Small local chat models can give shallow or wrong answers; always verify.
- The reference-book loader reads limited pages per PDF and cannot read scanned PDFs.

## Author

**Prathmesh Girme** · [GitHub](https://github.com/Prathmesh-Girme)