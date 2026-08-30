# TP 4.a — Agents IA en Python : LangChain ReAct → LangGraph Adaptive RAG

> **Plateforme :** Python (LangChain + LangGraph).
> **Notebook :** [`agent-research-assistant.ipynb`](./agent-research-assistant.ipynb).
> **Durée :** ~ 2 h 45 · **Difficulté :** ★★☆

Premier TP du module 04. On construit un **agent IA en code**, puis on le compare à son pendant no-code (n8n, [`../TP-n8n/`](../TP-n8n/)).

---

## Use case — AI Research Assistant

Un agent qui répond à des questions de recherche IA en consultant **3 outils** :

1. **Retriever Chroma** local — corpus IA du TP 3 (Transformer, RAG, fine-tuning, vector DBs).
2. **Tavily Search** — recherche web LLM-friendly (free tier 1 000 req/mois).
3. **arXiv** — papiers scientifiques (sortie bornée à 1 200 caractères, pannes converties en observation).

La progression pédagogique : **agent ReAct simple (LangChain) → workflow Adaptive RAG contrôlé (LangGraph) → comparaison** sur un golden set de 5 questions.

---

## Objectifs

À l'issue de ce TP, vous serez capable de :

1. **Construire un agent ReAct** avec **LangChain** : transformer le retriever du TP 3 en outil, ajouter Tavily et arXiv, observer la boucle *Thought → Action → Observation*.
2. **Identifier les limites** d'un ReAct pur : boucles, hallucinations, pas d'auto-évaluation.
3. **Construire un workflow Adaptive RAG** avec **LangGraph** : `StateGraph` + 6 nodes + edges conditionnels (`grade_docs`, `grade_answer`, `rewrite`, `web_search`).
4. **Comparer** ReAct vs Adaptive RAG sur les mêmes 5 questions : qualité, latence, coût.
5. **Reconnaître** les 6 *Agentic Design Patterns* (Anthropic 2024) à l'œuvre dans le code.
6. **Faire converger un agent** — la partie la moins visible et la plus décisive :
   - **Schéma d'outil** : un outil déclaré avec `@tool` expose un paramètre nommé (`query`) ; `Tool(func=...)` expose un `tool_input` générique, que les traces affichent en `__arg1`. Le modèle choisit mieux quand il sait ce qu'on attend.
   - **Volume des observations** : une sortie d'outil trop massive noie le modèle, qui relance l'outil jusqu'à épuiser la limite de récursion.
   - **Règles d'arrêt** : `recursion_limit` est le filet de sécurité du framework — il lève une exception, il ne rend pas de réponse. Les vraies règles d'arrêt (budget d'outils dans le system prompt, `MAX_GENERATIONS`, plafond de réécritures) appartiennent à votre agent.
   - **Pannes d'outil** : une API tierce qui répond 503 ne doit pas tuer le tour d'agent — l'échec revient au modèle comme une observation ordinaire.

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
- **Clé API Groq** (gratuite) — <https://console.groq.com> → variable `GROQ_API_KEY`. **Obligatoire.**
- **Clé API Tavily** (gratuite, 1 000 req/mois) — <https://tavily.com> → variable `TAVILY_API_KEY`. *Optionnelle* : sans elle, la recherche web est désactivée et le reste du TP fonctionne.
- TP 1, 2 et 3 conseillés — mais ce notebook est **autonome** : il reconstruit le retriever Chroma localement (corpus inliné, pas de fichier externe).

Les clés sont lues dans le `.env` de la **racine du dépôt** (`cp .env.example .env`). La cellule 0.2 affiche le fichier qu'elle a effectivement chargé — un `.env` local qui traînerait avec une clé périmée ne peut plus masquer celui de la racine.

**Modèle** : `openai/gpt-oss-120b` via Groq, surchargeable sans toucher au code avec `TP4_MODEL=<id>` dans le `.env`. C'est un modèle **à raisonnement** : il réfléchit avant de répondre, et cette réflexion consomme le budget `max_tokens` sans apparaître dans la réponse — d'où le `MAX_TOKENS = 2000` explicite de la cellule 0.2. Trop bas, les nodes `grade_*` reçoivent du vide au lieu de leur JSON et le graphe part dans la mauvaise branche.

## Installation

```bash
conda activate gai
pip install -r ../../requirements.txt     # fichier unifié de la formation
```

Les cellules `pip install` du notebook sont **commentées** : décommentez-les uniquement sur Colab ou dans un environnement vierge.

## Lancement

```bash
jupyter notebook agent-research-assistant.ipynb
```

Puis **Run All**. Le notebook fonctionne aussi **sans clé Tavily** : les cellules concernées affichent `[Tavily désactivé]` et le workflow Adaptive RAG saute la branche web fallback.

Comptez **~5 minutes** pour les deux exécutions du golden set (5 questions × 2 architectures) : les questions qui déclenchent une recherche web ou arXiv prennent 20 à 60 secondes chacune.

### Dépannage

| Symptôme | Cause | Correctif |
|---|---|---|
| `❌ clé manquante` en cellule 0.2 | `.env` introuvable ou `GROQ_API_KEY` vide | La cellule affiche le chemin du `.env` chargé — vérifier que c'est le bon |
| `Rate limit reached … tokens per day` | quota journalier du free tier épuisé. Un modèle à raisonnement le consomme vite, et ce TP fait **deux** passages complets sur le golden set | `TP4_MODEL=openai/gpt-oss-20b` (quota distinct) ou attendre la réinitialisation |
| `[arXiv indisponible …]` dans une trace | arXiv répond 503 par intermittence | Rien à faire : l'agent poursuit avec ses autres sources, c'est le comportement voulu |
| `[Limite de récursion atteinte]` | l'agent boucle sans converger | Vérifier les règles d'arrêt : budget d'outils du system prompt, `MAX_GENERATIONS`, plafond de réécritures |
| Une question hors-domaine traverse tout le graphe | le workflow Adaptive RAG n'a **pas** de branche de refus, contrairement à l'agent ReAct | C'est l'observation attendue en § 4.2 — et l'exercice proposé (ajouter un node `triage`) |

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

