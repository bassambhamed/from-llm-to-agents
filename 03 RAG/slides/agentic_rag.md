## Le contexte : pourquoi un agent ?

Un RAG **classique** suit un pipeline rigide :
```
Question → Embedding → Recherche vectorielle → Top-K chunks → LLM → Réponse
```

Le problème : ce pipeline traite toutes les questions de la même manière, sans réfléchir si c'est pertinent. Un **agent** ajoute une couche de raisonnement qui transforme le RAG en un système dynamique capable de prendre des décisions à chaque étape.

## 1. Décision : récupérer ou répondre direct ?

**Le problème** : tout le monde fait du RAG par réflexe, même quand c'est inutile. Si l'utilisateur dit *« Bonjour »* ou *« Quelle est la capitale de la France ? »*, lancer une recherche dans ta base vectorielle est :
- Coûteux (embeddings + appels DB + tokens)
- Lent (latence supplémentaire)
- Contre-productif (chunks non pertinents qui polluent le contexte)

**Ce que l'agent fait** : avant toute action, il évalue la question.

**Exemples concrets** :

| Question utilisateur | Décision de l'agent | Pourquoi |
|---|---|---|
| « Salut, comment ça va ? » | **Répondre direct** | Conversation, aucun fait à récupérer |
| « Qu'est-ce qu'un Transformer ? » | **Répondre direct** | Connaissance générale du LLM suffit |
| « Quelle est la politique de congés de notre entreprise ? » | **Récupérer** | Connaissance interne spécifique |
| « Reformule ta réponse précédente plus court » | **Répondre direct** | Action sur le contexte existant |
| « Quels sont les bugs ouverts sur le projet Alpha ? » | **Récupérer** | Données dynamiques internes |

**Comment c'est implémenté** : généralement un premier appel LLM avec un prompt du type *« Cette question nécessite-t-elle une recherche dans la base de connaissances ? Réponds JSON : {needs_retrieval: bool, reason: str} »*.

## 2. Routage : Vector, Graph, SQL, web, arXiv ?

**Le problème** : une fois qu'on a décidé de récupérer, **où chercher ?** Une entreprise mature a souvent plusieurs sources :

- 📊 Base vectorielle (documentation, wiki, PDFs)
- 🕸️ Graphe de connaissances (relations entre entités)
- 🗄️ Base SQL (données structurées : ventes, RH, finances)
- 🌐 Web (actualités, infos récentes)
- 📚 arXiv / PubMed (recherche scientifique)
- 📧 Gmail / Slack / Drive (données utilisateur)

**Ce que l'agent fait** : il analyse la nature de la question et sélectionne **la bonne source** (ou plusieurs).

**Exemples concrets** :

| Question | Route choisie | Pourquoi |
|---|---|---|
| « Résume la doc d'onboarding » | **Vector** | Texte non structuré, similarité sémantique |
| « Quels modèles dérivent de BERT ? » | **Graph** | Question relationnelle multi-hop |
| « Quel a été notre CA en mars 2026 ? » | **SQL** | Donnée chiffrée structurée |
| « Qui a gagné les élections américaines de 2024 ? » | **Web** | Info actuelle, hors corpus interne |
| « Derniers papiers sur les Mixture of Experts » | **arXiv** | Recherche scientifique récente |
| « Compare nos ventes Q1 avec les tendances du marché » | **SQL + Web** | Routage multi-sources |

**Comment c'est implémenté** : un LLM-router avec une description de chaque outil et une fonction de classification. Frameworks : **LangGraph**, **LlamaIndex RouterQueryEngine**, **CrewAI**.

## 3. Décomposition : éclater une question

**Le problème** : les questions complexes ne peuvent pas être traitées en un seul retrieval. Exemple :

> *« Compare les architectures de BERT et GPT-3, et explique pourquoi GPT-3 est meilleur pour la génération mais moins bon pour la classification »*

Cette question contient en réalité **4 sous-questions** :
1. Quelle est l'architecture de BERT ?
2. Quelle est l'architecture de GPT-3 ?
3. Pourquoi GPT-3 excelle en génération ?
4. Pourquoi BERT excelle en classification ?

Un retrieval unique avec cette question entière ramènerait des chunks moyens sur tout, sans précision.

**Ce que l'agent fait** : il décompose la question en sous-requêtes, lance un retrieval pour chacune, puis synthétise.

**Exemples concrets** :

**Question initiale** : *« Quels employés du département R&D travaillent sur des projets en retard et ont une habilitation niveau secret ? »*

**Décomposition par l'agent** :
- Sous-Q1 : *Qui sont les employés du département R&D ?* → SQL
- Sous-Q2 : *Quels projets R&D sont en retard ?* → SQL
- Sous-Q3 : *Qui a une habilitation niveau secret ?* → Graph (relations RH)
- Synthèse : intersection des trois ensembles

**Question initiale** : *« Quel est l'impact de la réforme des retraites de 2023 sur notre population d'employés ? »*

**Décomposition** :
- Sous-Q1 : *Que contient la réforme de 2023 ?* → Web/Vector (textes juridiques)
- Sous-Q2 : *Quelle est la pyramide des âges de nos employés ?* → SQL
- Sous-Q3 : *Quels articles de la réforme s'appliquent à quels profils ?* → croisement

**Comment c'est implémenté** : technique du **query decomposition** ou **multi-query** (LangChain `MultiQueryRetriever`, LlamaIndex `SubQuestionQueryEngine`).

## 4. Auto-critique : preuves suffisantes ?

**Le problème** : un RAG classique fait confiance aveuglément à ce qu'il récupère. Mais souvent :
- Les chunks récupérés sont **hors-sujet** (similarité sémantique trompeuse)
- Les chunks sont **insuffisants** pour répondre complètement
- La réponse générée est **hallucinée** par rapport aux sources
- La réponse ne **répond pas vraiment** à la question posée

**Ce que l'agent fait** : il ajoute deux étapes de notation (grading) :

### A. Grade documents (avant génération)

Pour chaque chunk récupéré, l'agent demande au LLM : *« Ce document est-il pertinent pour répondre à la question ? OUI/NON »*

→ On filtre les chunks non pertinents avant de générer.

**Exemple** :
- Question : *« Quelle est la politique de télétravail ? »*
- Chunk récupéré : *« La politique de remboursement des frais de déplacement... »*
- Grade : ❌ NON pertinent → écarté

### B. Grade answer (après génération)

L'agent vérifie deux choses :
- **Groundedness** : *« La réponse est-elle bien fondée sur les documents fournis ? »* (anti-hallucination)
- **Helpfulness** : *« La réponse traite-t-elle bien la question initiale ? »*

**Exemple** :
- Question : *« Combien de jours de congés par an ? »*
- Réponse générée : *« Les congés sont gérés par le SIRH. »*
- Grade helpfulness : ❌ Ne répond pas → relancer

**Comment c'est implémenté** : c'est le pattern central de **Self-RAG** et **CRAG (Corrective RAG)**, deux papiers fondateurs. LangGraph propose des templates prêts à l'emploi.

## 5. Itération : relancer, élargir, fallback web

**Le problème** : si l'auto-critique conclut que la réponse est mauvaise, que fait-on ? Un RAG classique abandonne. Un agent **itère**.

**Ce que l'agent fait** : il met en place des stratégies de récupération de l'échec.

**Exemples de stratégies** :

| Diagnostic | Action de l'agent |
|---|---|
| Documents non pertinents récupérés | **Reformuler la question** (query rewriting) et relancer |
| Pas assez de documents trouvés | **Élargir** : baisser le seuil de similarité, augmenter top-K |
| Question hors corpus | **Fallback web search** (Tavily, Brave, Google) |
| Réponse hallucinée | **Relancer la génération** avec instructions plus strictes |
| Question ambiguë | **Demander une clarification** à l'utilisateur |
| Échec persistant | **Avouer l'ignorance** plutôt qu'halluciner |

**Exemple concret de boucle** :

```
Q : "Quelle est notre stratégie IA pour 2026 ?"
│
├─ Tentative 1 : recherche dans Vector DB interne
│  └─ Documents récupérés : non pertinents (parlent de 2024)
│  └─ Grade docs : ❌
│
├─ Tentative 2 : reformulation → "roadmap intelligence artificielle 2026"
│  └─ Documents récupérés : 2 chunks faibles
│  └─ Réponse générée puis gradée : ❌ insuffisante
│
├─ Tentative 3 : fallback web (peut-être communiqué de presse récent)
│  └─ Trouve un article du blog corporate
│  └─ Grade answer : ✅
│
└─ Réponse finale + citations web
```

**Comment c'est implémenté** : c'est le cœur d'**Adaptive RAG** et de **CRAG**. Implémenté typiquement avec des state machines (LangGraph) ou des loops d'agents (CrewAI, AutoGen).

## Synthèse : l'architecture complète d'un RAG agentique

![flux_agent_rag.svg]

## Le vrai gain : robustesse et coût maîtrisé

L'agent ne sert pas juste à « faire plus intelligent ». Concrètement, il apporte :

- **Économie** : ne pas faire de retrieval inutile (décision)
- **Précision** : aller chercher à la bonne source (routage)
- **Couverture** : traiter les questions complexes (décomposition)
- **Fiabilité** : ne pas halluciner silencieusement (auto-critique)
- **Résilience** : se remettre des échecs (itération)

C'est ce qui permet de passer d'un démo RAG « qui marche en présentation » à un système RAG **fiable en production**.
