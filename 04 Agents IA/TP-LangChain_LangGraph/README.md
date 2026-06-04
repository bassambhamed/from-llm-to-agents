# TP 4.a — Agents IA en Python : LangChain ReAct → LangGraph Adaptive RAG

> **Plateforme :** Python (LangChain + LangGraph).
> **Notebook :** [`agent-research-assistant.ipynb`](./agent-research-assistant.ipynb).
> **Durée :** ~ 2 h 15 · **Difficulté :** ★★☆

Premier des trois TP du module 04. On construit un **agent IA en code**, puis on le compare à ses pendants no-code (n8n, `../TP-n8n/`) et low-code (Power Automate, `../TP-PowerAutomate/`).

---

## Use case — AI Research Assistant

Un agent qui répond à des questions de recherche IA en consultant **3 outils** :

1. **Retriever Chroma** local — corpus IA du TP 3 (Transformer, RAG, fine-tuning, vector DBs).
2. **Tavily Search** — recherche web LLM-friendly (free tier 1 000 req/mois).
3. **arXiv** — papiers scientifiques récents.

La progression pédagogique : **agent ReAct simple (LangChain) → workflow Adaptive RAG contrôlé (LangGraph) → comparaison** sur un golden set de 5 questions.

---

## Objectifs

À l'issue de ce TP, vous serez capable de :

1. **Construire un agent ReAct** avec **LangChain** : transformer le retriever du TP 3 en outil, ajouter Tavily et arXiv, observer la boucle *Thought → Action → Observation*.
2. **Identifier les limites** d'un ReAct pur : boucles, hallucinations, pas d'auto-évaluation.
3. **Construire un workflow Adaptive RAG** avec **LangGraph** : `StateGraph` + 6 nodes + edges conditionnels (`grade_docs`, `grade_answer`, `rewrite`, `web_search`).
4. **Comparer** ReAct vs Adaptive RAG sur les mêmes 5 questions : qualité, latence, coût.
5. **Reconnaître** les 6 *Agentic Design Patterns* (Anthropic 2024) à l'œuvre dans le code.

---

## Plan

| Partie | Sujet | Durée |
|---|---|---|
| 0 | Setup (Groq, dépendances, retriever Chroma) | 15 min |
| 1 | LangChain ReAct sur 5 questions du golden set | 50 min |
| 2 | Limites observées de ReAct | 15 min |
| 3 | LangGraph Adaptive RAG (6 nodes, edges conditionnels) | 60 min |
| 4 | Comparaison ReAct vs Adaptive RAG | 20 min |
| 5 | Synthèse + 6 Agentic Design Patterns | 5 min |

---

## Pré-requis

- **Python 3.10+** avec Jupyter (kernel `gai` — voir [`../../setup.md`](../../setup.md)).
- **Clé API Groq** (gratuite) — <https://console.groq.com> → variable `GROQ_API_KEY`.
- **Clé API Tavily** (gratuite, 1 000 req/mois) — <https://tavily.com> → variable `TAVILY_API_KEY`.
- TP 1, 2 et 3 conseillés — mais ce notebook est **autonome** : il reconstruit le retriever Chroma localement.

Les clés sont lues depuis le fichier `.env` à la racine du dépôt (`load_dotenv()`).

## Installation

```bash
pip install langchain langchain-community langchain-groq langchain-huggingface
pip install langgraph
pip install tavily-python arxiv
pip install chromadb sentence-transformers tiktoken
```

(Déjà couvert par le `requirements.txt` racine si l'environnement `gai` est en place.)

## Lancement

```bash
jupyter notebook agent-research-assistant.ipynb
```

Puis **Run All**. Le notebook fonctionne aussi **sans clé Tavily** : les cellules concernées affichent `[Tavily désactivé]` et le workflow Adaptive RAG saute la branche web fallback.

---

## Livrables attendus

- Notebook exécuté de bout en bout.
- 5 traces ReAct + 5 traces LangGraph commentées.
- Tableau comparatif (latence, outils, succès) sur le golden set.
- *(Optionnel)* Activation de **LangSmith** pour inspecter les traces.

---

## Suite du module

| TP | Dossier | Ce qu'on construit |
|---|---|---|
| 4.b — n8n | [`../TP-n8n/`](../TP-n8n/) | Briefing matinal Gmail + Calendar + Drive + Slack, en no-code |
| 4.c — Power Automate | [`../TP-PowerAutomate/`](../TP-PowerAutomate/) | 5 scénarios Office 365, du workflow déterministe à l'agent ReAct |
