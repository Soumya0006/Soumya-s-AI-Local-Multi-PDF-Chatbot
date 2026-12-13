<div align="center">

# 🤖 Soumya’s AI: Local Multi-PDF Chatbot

**A chatbot that answers questions about your PDFs, running on your own computer with Ollama. No paid API and no API key.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?logo=ollama&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vector%20Search-013243?logo=numpy&logoColor=white)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Key Features](#-key-features)
- [Project Structure](#-project-structure)
- [Explore the Files](#-explore-the-files)
- [How It Works](#-how-it-works)
- [Installation & Usage](#-installation--usage)
- [Tech Stack](#️-tech-stack)
- [Limitations](#️-limitations)
- [Contact](#-contact)

---

## 📖 Overview

Soumya’s AI lets you attach PDFs in a chat window and ask about them. It finds the most relevant passages, sends them to a local language model and shows which documents and pages it used. It also answers general questions without a PDF.

---

## 🎥 Demo

![App demo](assets/demo.gif)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 📎 **Multiple PDFs** | Attach one or more files from the chat box |
| 📄 **Page Sources** | PDF answers list the document and page numbers used |
| 📝 **Summaries** | Explains each PDF separately |
| 🔍 **Skill Search** | Finds which project mentions Python, SQL, Power BI and more |
| 💬 **Saved Chats** | Chat history is stored on your computer |
| ⚡ **Caching** | Each PDF is embedded only once |

---

## 📁 Project Structure

```text
soumyas-ai-pdf-chatbot/
│
├── 🐍 mini_chat_app.py                    # Streamlit application
├── 📓 notebooks/Mini_Chat_App_Complete.ipynb   # Step-by-step build
├── 🖼️ assets/                             # Demo GIF and screenshot
├── 📦 requirements.txt                    # Dependencies
└── 📄 README.md
```

---

## 🔎 Explore the Files

Click any file to open it on GitHub.

| File | Click to View | What You’ll See |
|---|---|---|
| 🐍 App | [**mini_chat_app.py**](./mini_chat_app.py) | Streamlit app source code |
| 📓 Notebook | [**Mini_Chat_App_Complete.ipynb**](./notebooks/Mini_Chat_App_Complete.ipynb) | Step-by-step build of the app |
| 📦 Dependencies | [**requirements.txt**](./requirements.txt) | Python packages needed |
| 🎥 Demo | [**demo.gif**](./assets/demo.gif) | App walkthrough |
| 🖼️ Screenshot | [**screenshot.png**](./assets/screenshot.png) | The chat screen |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[Upload PDF] --> B[Extract text] --> C[Split into chunks] --> D[Create embeddings]
    E[Question] --> F[Router] --> G[Rank chunks]
    D --> G --> H[Local model] --> I[Answer with sources]
```

| Item | Details |
|---|---|
| **Chat model** | `qwen2.5:1.5b` |
| **Embedding model** | `nomic-embed-text` |
| **Chunk size** | About 800 characters |
| **Ranking** | 75% cosine similarity + 25% keyword overlap |
| **Weak matches** | Refused below a score of 0.30, except for broad questions |

The diagram shows the normal question path. Summaries, skill searches and general questions take shorter routes.

---

## 🚀 Installation & Usage

Install [Python](https://www.python.org) and [Ollama](https://ollama.com) first.

```bash
git clone https://github.com/your-username/soumyas-ai-pdf-chatbot.git
cd soumyas-ai-pdf-chatbot
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
pip install -r requirements.txt
streamlit run mini_chat_app.py
```

The app opens at `http://localhost:8501`.

### How to Use

1. Attach your PDFs with the button in the chat box.
2. Ask a question, or type **explain** for a summary.
3. Name a file or say **all PDFs** to search more than the latest one.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Web Framework | Streamlit |
| Local AI | Ollama |
| PDF Reading | PyMuPDF |
| Similarity Search | NumPy |

---

## ⚠️ Limitations

- Scanned PDFs are not supported (no OCR).
- A normal question searches only the latest PDF unless you name a file or say “all PDFs”.
- Summaries use only the first 3,500 characters of each PDF.
- A small model can make mistakes, so check important answers against the source.

---

## 📬 Contact

| Platform | Link |
|---|---|
| 👤 **Name** | Soumya Ranjan Das |
| 💼 **LinkedIn** | [linkedin.com/in/your-profile](https://www.linkedin.com/in/your-profile) |
| 📧 **Email** | your.email@example.com |
| 🐙 **GitHub** | [github.com/your-username](https://github.com/your-username) |

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
