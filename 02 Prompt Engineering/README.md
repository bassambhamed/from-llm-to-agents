# Module 02 — Prompt Engineering

**Module 2 · 1 h 30 (cours) + 3 h (TP 2)**

Second module de la formation *IA générative · LLMs · Prompt Engineering · RAG · Agents IA & Automatisation*. Il transforme la capacité acquise au Module 01 (appeler un LLM) en **compétence productive** : formuler des prompts robustes, reproductibles et versionnés, capables de tenir en production.

Le prompt est l'**interface de programmation des LLMs**. La qualité d'un système RAG (Module 03) ou d'un agent IA (Module 04) dépend directement de la qualité des prompts qui les pilotent — system prompt d'agent, prompt d'augmentation RAG, prompts de techniques avancées (Query Rewriting, Multi-Query, HyDE).

---

## Public & prérequis

- **Cible** : ingénieurs DATA, data scientists, développeurs IA, profils techniques travaillant avec des LLMs.
- **Prérequis** : **Module 01 validé** — savoir appeler un LLM via API, comprendre `temperature` / `top-p`, avoir manipulé un notebook Python.
- **Matériel** :
  - Python 3.10+ avec Jupyter.
  - **Clé API Groq** (gratuite, free tier) — création en 30 secondes sur **https://console.groq.com**, à placer dans le `.env` de la racine (cf. [`.env.example`](../.env.example)).

> Contrairement au TP 1, **ce TP ne fonctionne pas sans clé** : il n'y a pas de modèle local de repli, chaque technique se démontre par un appel API.

---

## Objectifs pédagogiques

À l'issue du module, le participant est capable de :

1. **Structurer** un prompt selon l'anatomie *Rôle / Contexte / Instructions / Contraintes / Exemples* et évaluer sa qualité.
2. **Choisir et appliquer** la technique adaptée : Zero-Shot, Few-Shot, Chain-of-Thought, Self-Consistency, Role Prompting, balises XML, Generate Knowledge, Prompt Chaining, Directional Stimulus, ReAct, Indice de confiance — toutes pratiquées au TP. *Tree of Thoughts* et *Active-Prompt* sont traitées au cours (slides, partie 3) sans exercice dédié.
3. **Construire** des prompts production-ready pour 5 cas d'usage concrets (résumé multi-niveau, classification multi-labels, extraction JSON, génération de code, Q&A RAG).
4. **Détecter et mitiger** les risques : prompt injection, fuite de secrets (clés API, tokens), hallucinations.
5. **Versionner** une bibliothèque de prompts comme un artefact logiciel (id, version, tests, métriques).

---

## Contenu

### Cours — 1 h 30 (slides : `slides/prompt-engineering.pdf`)

Le support couvre **4 parties** :

| # | Partie | Contenu clé |
|---|---|---|
| 1 | **Fondamentaux** | Anatomie du prompt (4 éléments), 4 qualités (clarté, spécificité, contexte, testabilité), prompt naïf vs structuré |
| 2 | **Techniques de base** | Zero-Shot, Few-Shot, Chain-of-Thought, Self-Consistency |
| 3 | **Techniques avancées** | Role Prompting, balises XML, Generate Knowledge, Prompt Chaining, Tree of Thoughts, Directional Stimulus, ReAct, Indice de confiance, Active-Prompt |
| 4 | **Applications pratiques** | 5 prompts production-ready, anti-patterns, sécurité (prompt injection, fuite de secrets), bibliothèque versionnée, checklist production |

### TP 2 — Prompt Engineering : du basique à l'avancé (3 h)

Notebook : **`TP/tp2-prompt-engineering.ipynb`** (10 parties, 0 → 9)

| Partie | Sujet | Durée |
|--------|-------|-------|
| 0 | Mise en place — config Groq, helper `chat()`, budget de tokens | 10 min |
| 1 | Anatomie et qualités d'un prompt — naïf vs structuré, **coût en tokens mesuré** | 20 min |
| 2 | Zero-Shot & Few-Shot — *ce que le Few-Shot transmet vraiment* : la convention d'équipe | 25 min |
| 3 | Chain-of-Thought, Self-Consistency, Role Prompting, balises XML | 30 min |
| 4 | Generate Knowledge, Prompt Chaining, Directional Stimulus | 20 min |
| 5 | ReAct & Indice de confiance | 20 min |
| 6 | 5 applications IA / LLM production-ready | 30 min |
| 7 | Anti-patterns & sécurité (prompt injection, fuite de secrets) | 15 min |
| 8 | Bibliothèque de prompts versionnée & checklist production | 5 min |
| 9 | Synthèse et transition vers TP3 (RAG) | 5 min |

> **Domaine d'application** : tous les exemples sont orientés **ingénierie IA** — sélection de modèles, fine-tuning (LoRA / QLoRA), RAG, évaluation, MLOps, AI safety, red-teaming. Les patterns se transposent à d'autres domaines (santé, juridique, retail, support technique, etc.).

---

## Stack technique

| Outil | Rôle |
|---|---|
| **Python 3.10+** + Jupyter | Environnement d'exécution |
| **`openai` SDK** | Client API OpenAI-compatible (Groq, OpenAI, Azure, NVIDIA NIM, Mistral) |
| **`python-dotenv`** | Lecture de la clé depuis `.env` — aucune clé en dur dans le notebook |
| **`openai/gpt-oss-120b` via Groq** | LLM principal — modèle **à raisonnement** en poids ouverts (120 B MoE), servi sur LPU |
| **`openai/gpt-oss-20b` via Groq** | LLM rapide, et **point de comparaison** : le § 2.1 montre qu'il n'apprend pas la convention transmise par Few-Shot, là où le 120 B y arrive |
| `collections.Counter`, `dataclasses` | Comptage des sorties, bibliothèque de prompts versionnée — **rien d'autre à installer** |

> **Pourquoi Groq ?** API **gratuite** (free tier), **OpenAI-compatible** (pattern réutilisable avec OpenAI / Azure / NVIDIA NIM / Mistral), **inférence ultra-rapide** (LPUs). Modèle utilisé : **`openai/gpt-oss-120b`**, à surcharger via `TP2_MODEL` dans le `.env`.
>
> **Ce que le choix d'un modèle à raisonnement change pour ce TP.** `gpt-oss` réfléchit avant de répondre ; ce raisonnement est renvoyé à part (champ `reasoning`) mais **consomme le budget `max_tokens`**. Deux conséquences pratiques, intégrées au notebook :
> - un `max_tokens` trop faible ne tronque pas la réponse, il la rend **vide** — le helper `chat()` le détecte et le dit, au lieu de planter ;
> - le paramètre **`reasoning_effort`** (`low` / `medium` / `high`) dose la réflexion et pilote directement la facture. Le TP est réglé sur `low`.
>
> Pédagogiquement, cela déplace l'intérêt de certaines techniques : le Chain-of-Thought ne sert plus à *faire* réfléchir le modèle (il le fait déjà) mais à rendre son raisonnement **explicite et auditable** ; et le Few-Shot ne sert plus à lui apprendre la tâche mais à lui transmettre **la convention de votre équipe** (§ 2.1).

---

## Contenu du dossier

```
02 Prompt Engineering/
├── README.md                          ← ce fichier
├── slides/
│   └── prompt-engineering.pdf         ← support de cours (44 slides)
└── TP/
    └── tp2-prompt-engineering.ipynb   ← notebook du TP 2 (10 parties)
```

---

## Lancement rapide

```bash
# 1. Environnement (détail complet dans setup.md, à la racine)
conda activate gai
pip install -r ../requirements.txt

# 2. Clé API : copier le modèle fourni, puis y mettre sa clé Groq
cd .. && cp .env.example .env      # une seule fois, depuis la racine
#   GROQ_API_KEY=gsk_...           ← https://console.groq.com

# 3. Lancer Jupyter, puis sélectionner le kernel « Python (gai) »
jupyter lab "02 Prompt Engineering/TP/tp2-prompt-engineering.ipynb"
```

Le notebook lit sa configuration dans le `.env` de la racine. Pour changer de
modèle sans toucher au code : `TP2_MODEL=openai/gpt-oss-20b`.

### Dépannage

| Symptôme | Cause | Correctif |
|---|---|---|
| `Clé : absente ou invalide` | `.env` introuvable ou variable vide | La cellule **0.2** affiche le chemin du `.env` qu'elle a trouvé — vérifier que c'est le bon |
| Clé corrigée, message inchangé | l'ancienne valeur est déjà dans l'environnement du kernel | Relancer la cellule 0.2 : elle recharge avec `override=True` (inutile de redémarrer le kernel) |
| `[réponse vide : les N tokens sont partis dans le raisonnement]` | budget trop serré : le modèle réfléchit avant d'écrire, et cette réflexion est facturée sur le même `max_tokens` | Augmenter `max_tokens`, ou baisser `REASONING_EFFORT` |
| `[Erreur API — … 429 … tokens per day]` | quota **journalier** du free tier épuisé (la réflexion compte double dans la facture) | Basculer sur `TP2_MODEL=openai/gpt-oss-20b` (quota distinct) ou attendre la réinitialisation |
| `[Erreur API — … 404 … does not exist]` | le modèle n'est plus servi par Groq (le catalogue bouge vite : `llama-3.3-70b-versatile` et `llama-3.1-8b-instant` ont disparu) | Choisir un modèle du catalogue courant et le poser dans `TP2_MODEL` |
| Réponse en tableau markdown là où on attend un mot | un modèle à raisonnement brode dès qu'on lui laisse de la place | Contraindre le **format dans le prompt** puis parser — jamais via un `max_tokens` minuscule (§ 2.1) |

> ⚠️ **Sécurité** — Ne jamais coller une clé API dans une cellule de code Jupyter. Toujours via `os.environ.get()` après un `export` shell ou un fichier `.env` git-ignoré. Le notebook contient une démo de **masquage de secrets** (`sk-...`, `gsk_...`, `hf_...`, JWT) pour ce risque précis.

---

## Lien avec la suite

Ce module est un **pivot** de la formation :

- **Module 03 — RAG** : le **prompt d'augmentation** RAG (*« réponds UNIQUEMENT à partir du contexte »*) et les garde-fous anti-hallucination sont directement réutilisés. Les techniques **Advanced RAG** (Query Rewriting, Multi-Query, HyDE) sont essentiellement des **patterns de prompts** sur la requête utilisateur.
- **Module 04 — Agents IA** :
  - **TP 4.a (LangChain + LangGraph)** — le pattern **ReAct** vu ici est implémenté nativement par `create_react_agent` ; l'**Adaptive RAG** (grade docs / grade answer) repose sur des prompts d'auto-critique, technique vue dans la partie *Indice de confiance*. Le system prompt de l'agent reprend tous les patterns du Module 02 (rôle, contraintes, format, garde-fous).
  - **TP 4.b (n8n)** — le node `AI Agent` reprend le même pattern ReAct en no-code, avec des system prompts qu'il faut savoir rédiger, et des *Structured Output Parsers* qui exigent du **JSON valide** exploitable par le flux.

> *Aujourd'hui : un humain prompte un LLM. Demain : un agent prompte un LLM en boucle. Les bons prompts deviennent l'infrastructure de l'IA.*
