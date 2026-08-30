# TP 3 — Application RAG (Basic + Advanced + Graph bonus)

Application full-stack de démonstration du **TP 3** de la formation. Implémente :

- **Basic RAG** : ingestion (LangChain loaders) → chunking (`RecursiveCharacterTextSplitter`) → embeddings (`all-MiniLM-L6-v2`) → indexation (Chroma + BM25) → retrieval hybride (RRF) → reranking cross-encoder → génération.
- **Advanced RAG** : Query Rewriting, Multi-Query (RRF de N reformulations), HyDE (*Hypothetical Document Embeddings*), Lost-in-the-middle reorder.
- **Graph RAG** *(bonus)* : extraction d'entités/relations, graphe NetworkX, détection de communautés, retrieval local + global.

## Architecture

```
┌─────────────────┐         ┌─────────────────────┐
│  UI Streamlit   │◄──────► │  Backend FastAPI    │
│  (port 8501)    │  HTTP   │   (port 8000)       │
│                 │         │                     │
│ • Chat          │         │  • /query           │
│ • Comparateur   │         │  • /preview/*       │
│ • Graph RAG     │         │  • /query/graph     │
│ • Embeddings    │         │  • /embeddings      │
│ • Graphe        │         │  • /graph           │
│ • Évaluation    │         │  • /evaluate        │
└─────────────────┘         └──────────┬──────────┘
                                       │
                            ┌──────────▼──────────┐
                            │    RAGEngine        │
                            │                     │
                            │ • LangChain loaders │
                            │ • LangChain         │
                            │   splitters         │
                            │ • SentenceTransf.   │
                            │ • ChromaDB (HNSW)   │
                            │ • BM25 + RRF        │
                            │ • CrossEncoder      │
                            │ • NetworkX graph    │
                            │ • Groq (LLM)        │
                            └─────────────────────┘
```

## Fonctionnalités

| Page | Description |
|---|---|
| **💬 Chat** | Pipeline complet avec menus déroulants : retrieval (dense/sparse/hybrid), technique avancée (Aucune / Query Rewriting / Multi-Query / HyDE), reranking, lost-in-the-middle reorder. Affiche les étapes intermédiaires. |
| **🧪 Comparateur de techniques** | Lance la même question avec plusieurs configurations en parallèle, affiche réponses + sources + variantes/réponse hypothétique côte à côte. |
| **🕸️ Graph RAG** | Mode dédié : retrieval local (entités ancrées) + global (résumés de communautés) + chunks vectoriels. |
| **📊 Embeddings** | Projection PCA 2D et 3D, exploration interactive (Plotly). |
| **🌐 Knowledge Graph** | Visualisation interactive du graphe (entités, relations, communautés, top entités). |
| **📈 Évaluation** | Hit Rate @5 et MRR @5 sur le golden set, comparaison Dense / Sparse / Hybrid. |

## Pré-requis

- **Python 3.10+**
- **Clé API Groq** (gratuite, 30 secondes) :
  1. Aller sur **https://console.groq.com**
  2. Se connecter (Google / GitHub) — pas de carte bancaire
  3. *API Keys → Create API Key* — copier la clé `gsk_...`

## Installation

```bash
cd "03 RAG/rag-app"
pip install -r requirements.txt

# Téléchargement one-shot des modèles HuggingFace (puis utilisable hors-ligne)
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
  SentenceTransformer('all-MiniLM-L6-v2'); \
  CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

## Configuration (.env)

Le dossier contient un fichier **`.env`** (chargé automatiquement par `python-dotenv` au démarrage). Renseignez votre clé Groq :

```dotenv
GROQ_API_KEY=gsk_votre_cle_ici

# Optionnel — surcharge des modèles par défaut
# LLM_MODEL=openai/gpt-oss-120b
# REASONING_EFFORT=low            # low | medium | high
# EMBED_MODEL=all-MiniLM-L6-v2
# RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

> Alternative : `export GROQ_API_KEY="gsk_..."` dans le shell — les variables d'environnement priment sur le `.env`.

## Lancement

Ouvrir **deux terminaux** depuis ce dossier :

**Terminal 1 — backend FastAPI :**
```bash
python api.py            # ou : uvicorn api:app --reload --port 8000
```

**Terminal 2 — dashboard Streamlit :**
```bash
streamlit run dashboard.py
```

L'API tourne sur `http://localhost:8000` (indexation automatique au démarrage).
Le dashboard ouvre sur `http://localhost:8501`.

> Pour pointer une API sur un autre hôte ou port : `RAG_API_URL=http://127.0.0.1:9000 streamlit run dashboard.py`.

## Endpoints de l'API

| Méthode | Endpoint | Description |
|---|---|---|
| `GET`  | `/`                       | Health check |
| `POST` | `/ingest`                 | Ré-indexe `sample_data/` |
| `POST` | `/query`                  | RAG complet avec toggles Advanced (rewriting, multi-query, hyde, lim_reorder, reranking, `rerank_min_score`) |
| `POST` | `/preview/rewrite`        | Aperçu de la requête réécrite |
| `POST` | `/preview/multi-query`    | Aperçu des N reformulations |
| `POST` | `/preview/hyde`           | Aperçu de la réponse hypothétique |
| `POST` | `/query/graph`            | Graph RAG (graphe + retrieval vectoriel) |
| `GET`  | `/embeddings`             | PCA 2D des embeddings |
| `GET`  | `/embeddings/3d`          | PCA 3D des embeddings |
| `GET`  | `/graph`                  | Données du knowledge graph |
| `GET`  | `/stats`                  | Stats système (modèles, état, dispo API) |
| `GET`  | `/evaluate`               | Hit Rate / MRR sur le golden set |

### Exemple — appel `/query` avec Advanced RAG

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Comment fonctionne HNSW ?",
    "method": "hybrid",
    "top_k": 8,
    "rerank_top_k": 3,
    "use_reranking": true,
    "use_query_rewriting": false,
    "use_multi_query": true,
    "use_hyde": false,
    "use_lim_reorder": true,
    "rerank_min_score": 0.0
  }'
```

La réponse contient `answer`, `sources`, `effective_query`, `method_used`, et un objet `steps` avec les étapes intermédiaires (variantes générées, réponse hypothétique, effet du filtre de pertinence, etc.). Chaque source porte son `rerank_score` et un drapeau `relevant` (logit du cross-encoder > 0).

## Modèles utilisés

| Composant | Modèle | Notes |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` (384 dim) | Open-source, local |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Open-source, local |
| **LLM** | **`openai/gpt-oss-120b`** via **Groq** | Gratuit (free tier), ultra-rapide (LPU), modèle **à raisonnement** |

> **Configuration** — les clés sont lues dans le **`.env` de la racine du dépôt**, pas dans celui de l'app : un `.env` local qui traîne avec une clé périmée ne peut plus masquer la bonne. `GET /stats` renvoie le fichier effectivement utilisé (`env_file`). Le `.env` de `rag-app/` reste utile pour surcharger `LLM_MODEL`, `REASONING_EFFORT`, `EMBED_MODEL` ou `RERANKER_MODEL`.
>
> **Modèle à raisonnement** — `gpt-oss` réfléchit avant de répondre. Ce raisonnement n'apparaît pas dans la réponse mais **consomme `max_tokens`** : un budget trop serré renvoie une réponse **vide**, pas tronquée. `_llm()` détecte le cas et le dit ; `REASONING_EFFORT` (défaut `low`) dose la dépense. Le quota journalier du free tier part vite — `LLM_MODEL=openai/gpt-oss-20b` dispose d'un quota distinct.

### À savoir sur le reranker

Le cross-encoder renvoie un **logit**, pas une probabilité : positif = pertinent, négatif = non pertinent, échelle non bornée. Mesures sur `ms-marco-MiniLM-L-6-v2` :

| Cas | Score |
|---|---|
| Question EN sur passage EN pertinent | **+7,7** |
| Question **FR** sur le même passage EN | **+1,0** |
| Question EN sur passage hors sujet | **−11,4** |

Le modèle est entraîné sur de l'anglais : interrogé en français sur un corpus anglais, il reste ordonnant mais son échelle s'effondre. Deux conséquences :

- Sans filtre, `/query` renvoie toujours `rerank_top_k` chunks — y compris à −10, qui partent dans le prompt et diluent le contexte. Le paramètre **`rerank_min_score`** (case *« Écarter les chunks non pertinents »* dans le dashboard) les écarte, en gardant toujours le meilleur. Sur une question type, le prompt passe de 824 à 355 mots sans perdre la source réellement citée.
- **Il est désactivé par défaut**, précisément parce qu'un seuil à 0 serait trop agressif en usage français. Pour un usage FR sérieux, passer à un reranker multilingue : `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`.

## Corpus d'exemple

Le dossier `sample_data/` contient des documents pour la démo :
- `transformers.md` — Transformer, self-attention, encodage positionnel
- `rag_systems.md` — pipeline RAG, chunking, retrieval hybride, évaluation
- `vector_databases.md` — HNSW, similarité, ChromaDB, FAISS
- `finetuning.md` — LoRA, QLoRA, RLHF, DPO
- *(optionnel)* tout PDF déposé dans `sample_data/` est ingéré via `PyPDFLoader`

## Positionnement pédagogique

L'application matérialise le **TP 3** :
- **Partie A — Basic RAG** → page *Chat (Aucune technique avancée)*, *Embeddings*, *Évaluation*.
- **Partie B — Advanced RAG** → page *Chat (techniques avancées)*, *Comparateur*.
- **Partie C — Évaluation** → page *Évaluation*.
- **Partie D — Graph RAG (bonus)** → page *Graph RAG*, *Knowledge Graph*.

Le **module 4** réutilise les endpoints comme **outils** appelés par un **agent ReAct (LangChain)**, puis un **workflow Adaptive RAG (LangGraph)**, puis un **agent no-code (n8n)**.
