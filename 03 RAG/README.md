# Module 03 — RAG : Basic + Advanced + Évaluation (+ Graph bonus)

**Module 3 · 3 h (cours) + 3 h (TP 3)**

Troisième module de la formation *IA générative · LLMs · Prompt Engineering · RAG · Agents IA & Automatisation*. Il répond à la question opérationnelle la plus fréquente après les Modules 01 et 02 : **comment ancrer un LLM sur des données externes** (documentation technique, base de connaissances, référentiels, papiers scientifiques) **sans ré-entraîner le modèle** ?

Le module couvre **un pipeline RAG complet** — de l'ingestion à la génération sourcée — puis les **techniques avancées** (Query Rewriting, Multi-Query, HyDE, Lost-in-the-middle, Contextual Retrieval), l'**évaluation rigoureuse** (RAGas + LLM-as-a-judge), l'**observabilité** (LangSmith), et en bonus une approche **Graph RAG** sur le même corpus pour comparaison.

---

## Public & prérequis

- **Cible** : ingénieurs DATA (BI, Data Engineering, Opérations), data scientists, développeurs IA.
- **Prérequis** :
  - **Module 01 validé** — manipulation d'un LLM via API, notion d'embeddings.
  - **Module 02 validé** — rédaction de prompts structurés (le *prompt d'augmentation* est central en RAG).
  - Notions Python, manipulation de documents (Markdown, PDF, Web).
- **Matériel** :
  - Python 3.10+ avec Jupyter.
  - **Clé API Groq** (gratuite, free tier) — création en 30 secondes sur **https://console.groq.com**, à placer dans le `.env` de la racine (cf. [`.env.example`](../.env.example)).
  - ~2 Go d'espace disque pour les modèles d'embeddings et de reranking (téléchargés une fois, puis hors-ligne).

---

## Objectifs pédagogiques

À l'issue du module, le participant est capable de :

1. **Expliquer** pourquoi le RAG réduit les hallucinations, garantit la fraîcheur et permet la traçabilité des sources.
2. **Concevoir** un pipeline **Basic RAG** complet : loading (LangChain loaders) → chunking (LangChain splitters) → embeddings (Bi-encoder) → indexation (Chroma + BM25) → retrieval hybride (RRF) → reranking (Cross-encoder) → génération.
3. **Mettre en œuvre les techniques d'Advanced RAG** pour passer du prototype à un outil robuste : Query Rewriting, Multi-Query, HyDE, Lost-in-the-middle reorder, Contextual Retrieval.
4. **Évaluer** un pipeline avec **RAGas** (Faithfulness, Answer Relevancy, Context Precision/Recall) et le concept de **LLM-as-a-judge** ; **tracer** les exécutions avec **LangSmith**.
5. *(Bonus)* **Comprendre** la valeur ajoutée du **Graph RAG** pour les questions multi-hop et relationnelles, et **choisir** entre Basic / Advanced / Graph / Hybride selon le type de question.

---

## Contenu

### Cours — 3 h (slides : `slides/rag.pdf`)

Le support couvre **7 parties** :

| # | Partie | Contenu clé |
|---|---|---|
| 1 | **Principes & Basic RAG** | RAG vs fine-tuning vs long-context, LangChain loaders, chunking + Contextual Retrieval, Bi-encoder + MTEB, Vector stores HNSW vs IVF, retrieval hybride BM25 + RRF, reranking Cross-encoder vs Bi-encoder |
| 2 | **Vector RAG en détail** | Pipeline détaillé, forces, limites, cas d'échec |
| 3 | **Advanced RAG** | Lost in the Middle, Query Rewriting, Multi-Query, HyDE, récap coût/gain |
| 4 | **Évaluation & Observabilité** | RAGas (4 métriques + formules), LLM-as-a-judge, LangSmith |
| 5 | **Graph RAG** *(bonus)* | Motivation, extraction entités/relations, communautés, retrieval local/global |
| 6 | **Comparaison & Agentic RAG** | Vector vs Graph, anatomie d'un Agent IA, ReAct, 6 design patterns, Adaptive RAG |
| 7 | **Préparation TP 3** | Brief, structure 3h, livrables, critères d'évaluation |

> **Annexes formateur** (dans `slides/`) : [`metrics.md`](slides/metrics.md) — les métriques d'évaluation RAG démontées formule par formule · [`graph_vector.md`](slides/graph_vector.md) — quand Graph RAG bat Vector RAG · [`agentic_rag.md`](slides/agentic_rag.md) — ReAct et les design patterns agentiques, qui font le pont vers le Module 04.

### TP 3 — Pipeline RAG complet (3 h)

Notebook : **`TP/tp3-rag-pipeline-complet.ipynb`** *(84 cellules, 4 parties)*

| Temps | Partie | Contenu détaillé |
|---|---|---|
| **1 h 15** | **A — Basic RAG (pipeline détaillé)** | **Loading** : `TextLoader` (Markdown) + démos exécutées **PDF arXiv** (`PyPDFLoader`) et **Web** (`WebBaseLoader`), structure `Document` LangChain · **Chunking** : `RecursiveCharacterTextSplitter` (calibré sur tiktoken), effet de `chunk_size` / `chunk_overlap`, enrichissement par métadonnées, démo structure-aware `MarkdownHeaderTextSplitter` · **Embeddings** : Bi-encoder MiniLM, cosine / dot / L2, MTEB et critères de choix (BGE-M3, Jina v2…) · **Vector store** : Chroma (HNSW cosine), exact vs ANN, HNSW vs IVF, écosystème · **Phase online** : query embedding → retrieval dense top-k → prompt augmenté → génération |
| **45 min** | **B — Advanced RAG** | Contextual Retrieval (préfixage par LLM) · Query Rewriting · Multi-Query + RRF · HyDE · **Recherche hybride BM25 + dense fusionnés par RRF** · **Reranking cross-encoder** (bi-encoder vs cross-encoder, pipeline two-stage) · *Lost in the Middle* et ordonnancement du contexte |
| **30 min** | **C — Évaluation & Observabilité** | RAGas (Faithfulness, Answer Relevancy, Context Precision/Recall) avec **LLM-juge `openai/gpt-oss-120b` via Groq** (`reasoning_format="hidden"`) + cellule LangSmith (optionnelle) |
| **30–45 min** | **D — Graph RAG** *(bonus)* | Extraction entités/relations par LLM (JSON strict) avec repli par règles · graphe NetworkX · détection de communautés · retrieval local vs global · Graph RAG hybride · comparaison Vector vs Graph sur les mêmes questions |

> **Parti pris du notebook** — LangChain sert uniquement aux **briques** (loaders, splitters, vector store) ; l'orchestration reste en **Python pur**, pour garder visible ce qui part réellement au LLM.

Le TP est fourni à la fois comme **notebook pédagogique** (`TP/tp3-rag-pipeline-complet.ipynb`) et comme **application full-stack** de référence (`rag-app/` — API FastAPI + tableau de bord Streamlit avec menus déroulants pour chaque technique Advanced RAG).

---

## Stack technique

| Composant | Outil | Notes |
|---|---|---|
| Loaders | `langchain-community` (`PyPDFLoader`, `WebBaseLoader`, `TextLoader`) | Format `Document` standard |
| Splitters | `langchain-text-splitters` (`RecursiveCharacterTextSplitter` calibré tiktoken, `MarkdownHeaderTextSplitter`) | Chunking par tokens et structure-aware |
| Splitters avancés | `chonkie` (`SemanticChunker`, `SlumberChunker`) | **Mentionné pour aller plus loin — pas de démo exécutée dans le notebook** |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dim) | Bi-encoder, local, gratuit |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder, local, gratuit |
| Vector store | **ChromaDB** (HNSW cosine, in-memory) | Démarrage instantané ; FAISS / IVF sont comparés en théorie, pas installés |
| Sparse retrieval | `rank-bm25` | Fusion via RRF |
| **LLM** | **`openai/gpt-oss-120b` via Groq** (LangChain et SDK direct) | Free tier, OpenAI-compatible, ultra-rapide (LPU), **à raisonnement** |
| Évaluation | `ragas` + `langchain-groq` | LLM-as-a-judge avec `gpt-oss-120b` (`reasoning_format="hidden"` — le juge doit rendre du JSON, pas sa réflexion) |
| Observabilité | `langsmith` | Traçage end-to-end (optionnel) |
| Graphe | `networkx` | Détection de communautés (Leiden / Louvain) |
| Tokenizer | `tiktoken` (`cl100k_base`) | Calibrage de `chunk_size` et comptage du prompt |
| Configuration | `python-dotenv` | Le `.env` de la **racine** fait autorité ; un `.env` local ne peut plus masquer la clé |

> **Pourquoi Groq ?** API **gratuite** (free tier), **OpenAI-compatible** (pattern réutilisable avec OpenAI / Azure / NVIDIA NIM / Mistral), **ultra-rapide** (LPUs). Modèle utilisé : **`openai/gpt-oss-120b`** — 120 B en poids ouverts (MoE), surchargeable via `TP3_MODEL` dans le `.env`.
>
> **Deux points d'attention propres à un modèle à raisonnement, intégrés au notebook :**
> - Le raisonnement **consomme `max_tokens`** sans apparaître dans la réponse. Un budget trop serré renvoie une réponse **vide** — insidieux dans les étapes intermédiaires d'un RAG (réécriture de requête, contextualisation, HyDE), où le vide repart silencieusement dans le pipeline. Le helper `llm_chat()` détecte et signale ces cas.
> - **Le quota journalier part vite** (free tier : 200 k tokens/jour et par modèle — la réflexion est facturée). Un parcours complet A→D en consomme une part notable. Replis : `TP3_MODEL=openai/gpt-oss-20b` (quota distinct), `REASONING_EFFORT="low"` (défaut), ou borner la partie D via `MAX_DOCS_GRAPH`.

---

## Contenu du dossier

```
03 RAG/
├── README.md                          ← ce fichier
├── slides/
│   ├── rag.pdf                        ← support de cours principal
│   ├── agentic_rag.md / .pdf          ← annexe : Agentic RAG, ReAct, design patterns
│   ├── graph_vector.md / .pdf         ← annexe : Vector RAG vs Graph RAG
│   ├── metrics.md / .pdf              ← annexe : métriques d'évaluation RAG
│   └── flux_agent_rag.svg             ← schéma du flux agent + RAG
├── TP/
│   ├── tp3-rag-pipeline-complet.ipynb ← notebook du TP 3 (4 parties + bonus)
│   ├── requirements.txt               ← dépendances du TP seul
│   └── sample_data/                   ← corpus de démo
│       ├── transformers.md
│       ├── rag_systems.md
│       ├── vector_databases.md
│       ├── finetuning.md
│       └── AttentionIsAllYouNeed.pdf  ← démo du loader PDF
└── rag-app/                           ← application de référence (démo + bac à sable)
    ├── README.md                      ← guide d'installation et d'usage détaillé
    ├── .env                           ← surcharges locales (modèles) — pas les clés
    ├── api.py                         ← backend FastAPI (endpoints /query, /preview/*, /graph)
    ├── dashboard.py                   ← UI Streamlit (Chat, Comparateur, Graph RAG, Embeddings, KG, Eval)
    ├── rag_engine.py                  ← moteur RAG (Basic + Advanced + Graph)
    ├── requirements.txt
    └── sample_data/                   ← même corpus que TP/sample_data/
```

---

## Lancement rapide

### Notebook TP 3

```bash
# 1. Créer une clé Groq gratuite : https://console.groq.com
#    puis la mettre dans le .env de la racine (cp .env.example .env) :
#    GROQ_API_KEY=gsk_...

# 2. Installer les dépendances (fichier unifié à la racine du dépôt)
pip install -r ../requirements.txt
#    ou, pour ce seul TP :  pip install -r TP/requirements.txt

# 3. Lancer Jupyter
jupyter notebook TP/tp3-rag-pipeline-complet.ipynb
```

### Application `rag-app`

```bash
cd rag-app/
pip install -r requirements.txt

# La clé est lue dans le .env de la RACINE du dépôt (cp .env.example .env).
# rag-app/.env ne sert qu'à surcharger localement LLM_MODEL, REASONING_EFFORT,
# EMBED_MODEL ou RERANKER_MODEL — il ne peut plus masquer la clé de la racine.
# GET /stats renvoie le fichier réellement utilisé (champ `env_file`).

# Terminal 1 — backend FastAPI
python api.py            # ou : uvicorn api:app --reload

# Terminal 2 — dashboard Streamlit
streamlit run dashboard.py
```

L'API tourne sur `http://localhost:8000` (indexation automatique au démarrage). Le dashboard s'ouvre sur `http://localhost:8501` avec **6 pages** : Chat (avec menus déroulants pour chaque technique Advanced RAG), Comparateur de techniques, Graph RAG, Embeddings, Knowledge Graph, Évaluation.

---

## Lien avec la suite

Le pipeline RAG du TP 3 sert de **brique réutilisable** pour le **Module 04 — Agents IA** :

- **TP 4.a — LangChain + LangGraph (Python)** : un agent qui utilise le **retriever** du TP 3 via `retriever.as_tool()`, plus **Tavily** et **arXiv** — d'abord en **ReAct**, puis en **workflow Adaptive RAG** contrôlé (*grade docs → rewrite → grade answer → web fallback* ; patterns *Self-RAG* / *CRAG* / *Adaptive RAG*).
- **TP 4.b — n8n (no-code)** : un agent « briefing matinal » (Gmail/Calendar/Drive/Slack) avec le node **AI Agent** de n8n — pour comparer **code vs no-code**.

> *Module 3 : RAG **statique**. Module 4 : RAG **piloté par un agent**.*
