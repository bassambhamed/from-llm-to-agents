# Module 04 — Agents IA & Automatisation

**Jour 3 · 3 h (cours) + TP 4 en deux variantes**

Module final de la formation *From LLMs to Agents*. Il **capitalise sur les trois modules précédents** — LLM (01), Prompt Engineering (02), RAG (03) — pour construire des **agents IA opérationnels** sur **deux plateformes complémentaires**, et comprendre les arbitrages entre elles.

L'idée directrice : les mêmes concepts agentiques (outils, tool-use, boucle ReAct, LLM en exécution) se retrouvent partout — on les met en œuvre **en code** et **en no-code open-source**, pour que chaque participant reparte avec l'approche adaptée à son contexte.

---

## Les 2 TP du module

| TP | Plateforme | Use case | Notebook / Doc | Durée |
|---|---|---|---|---|
| **4.a** | **LangChain + LangGraph** (Python, code) | AI Research Assistant — ReAct → Adaptive RAG, 3 outils (Chroma, Tavily, arXiv) | [`TP-LangChain_LangGraph/`](./TP-LangChain_LangGraph/) | ~2 h 15 |
| **4.b** | **n8n** (no-code open-source, self-hosted) | Briefing matinal — Gmail + Calendar + Drive + Slack, déclencheur 8 h 30 | [`TP-n8n/`](./TP-n8n/) | ~1 h 30 |

Les deux TP sont **indépendants** : on peut suivre celui qui correspond à l'écosystème du participant, ou les enchaîner pour comparer les paradigmes.

---

## Public & prérequis

- **Cible** : ingénieurs data, data scientists, développeurs IA, profils techniques.
- **Prérequis communs** :
  - **Modules 01–03 validés** — LLM via API, prompts structurés (ReAct), pipeline RAG.
  - Clé API **Groq** gratuite (TP 4.a, 4.b).
- **Prérequis spécifiques** :
  - TP 4.a : Python 3.10+, Jupyter, clé **Tavily** (optionnelle).
  - TP 4.b : **Docker Desktop**, compte Google dédié, webhook Slack (optionnel).

---

## Objectifs pédagogiques

À l'issue du module, le participant est capable de :

1. **Décrire** l'anatomie d'un agent IA (system prompt, outils, mémoire, planification) et les *Agentic Design Patterns*.
2. **Construire** un agent **en code** avec LangChain (ReAct) puis le fiabiliser avec LangGraph (workflow contrôlé, Adaptive RAG).
3. **Construire** un agent **en no-code** avec n8n (AI Agent node, connecteurs Google/Slack, déclencheur planifié).
4. **Arbitrer** entre les approches selon contexte, gouvernance, portabilité et budget.
5. **Appliquer** les règles de gouvernance : journalisation, traçabilité, RGPD, *write tools en draft only*, résistance à l'injection.

---

## Cours — 3 h

| # | Module | Durée | Points clés |
|---|---|---|---|
| 1 | **Architecture d'un Agent IA** | 1 h 30 | System prompt · outils · mémoire · planification · typologies (conversationnel, décisionnel, autonome, multi-agents) · tool-use · gouvernance, KPIs, RGPD, DLP |
| 2 | **Adaptive RAG & frameworks** | 1 h 30 | Self-RAG · CRAG · Adaptive RAG · LangChain (`Tool`, retriever wrapping) · LangGraph (`StateGraph`, edges conditionnels, `create_react_agent`) · n8n (AI Agent node) |

Rappel transversal : l'agent = **ReAct industrialisé** (Module 02) + **outils réels** (dont le RAG du Module 03 repackagé) + **garde-fous**.

---

## Détail des TP

### TP 4.a — LangChain + LangGraph *(code)*

Un **AI Research Assistant** : retriever Chroma (corpus IA du TP 3) + Tavily + arXiv.
Progression : agent **ReAct** (LangChain) → on observe ses limites → workflow **Adaptive RAG** (LangGraph, 6 nodes, edges conditionnels) → comparaison sur un golden set de 5 questions → mapping des 6 *Agentic Design Patterns*.

→ Détail : [`TP-LangChain_LangGraph/README.md`](./TP-LangChain_LangGraph/README.md)

### TP 4.b — n8n *(no-code)*

Un **briefing matinal** généré tous les jours à 8 h 30 : prochaines réunions + contexte (mails, docs Drive), mails urgents avec brouillon de réponse, deadlines à risque. Stack Docker `n8n + Postgres + Qdrant`, AI Agent node, connecteurs Google + Slack, lecture **et** écriture (drafts Gmail jamais envoyés).

→ Détail : [`TP-n8n/morning-briefing.md`](./TP-n8n/morning-briefing.md) · setup : [`TP-n8n/setup.md`](./TP-n8n/setup.md) · OAuth Google : [`TP-n8n/morning-briefing-prerequis.md`](./TP-n8n/morning-briefing-prerequis.md)

---

## Contenu du dossier

```
04 Agents IA/
├── README.md                                   ← ce fichier (overview du module)
├── slides/
│   └── agents.pdf                              ← support de cours
│
├── TP-LangChain_LangGraph/                     ← TP 4.a (code)
│   ├── README.md
│   └── agent-research-assistant.ipynb          ← ReAct → Adaptive RAG (Chroma + Tavily + arXiv)
│
└── TP-n8n/                                      ← TP 4.b (no-code)
    ├── setup.md                                ← stack Docker n8n + Postgres + Qdrant
    ├── morning-briefing-prerequis.md           ← OAuth Google pas-à-pas
    ├── morning-briefing.md                     ← runbook du workflow (cron 8 h 30)
    ├── morning-briefing.json                    ← workflow n8n importable (Import from File)
    ├── docker-compose.yml
    └── workflow_briefing_quotidien_n8n.svg
```

---

## Lien avec les modules précédents

| Brique du Module 04 | Source |
|---|---|
| System prompt des agents (rôle, garde-fous, résistance injection) | **Module 02** — Prompt Engineering (ReAct, auto-critique) |
| Outil `rag_search` / retriever Chroma | **Module 03** — pipeline RAG repackagé comme outil d'agent |
| Paramètres de génération (`temperature`, `top-p`) | **Module 01** — API LLM |

---

## Synthèse & clôture de la formation (fin de Jour 3)

- Récap des 4 briques : **LLM → Prompt Engineering → RAG → Agents IA & Automatisation**.
- Mise en perspective des 2 plateformes : **code (LangChain/LangGraph) ↔ no-code (n8n)** — quand choisir quoi.
- Discussion : *« Quel agent allez-vous prototyper la semaine prochaine, et sur quelle plateforme ? »*
- Remise des livrables et bibliothèque de prompts consolidée.
