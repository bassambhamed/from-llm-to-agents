# TP 4.b — Agent IA en no-code avec n8n : « Briefing matinal »

> **Plateforme :** n8n (no-code, auto-hébergé via Docker).
> **Durée :** ~ 3 h · **Difficulté :** ★★☆
> **À faire avant la séance :** [`morning-briefing-prerequis.md`](./morning-briefing-prerequis.md) (~ 45 min de création de comptes).

Second TP du module 04. Après avoir construit un agent **en code** au [TP 4.a](../TP-LangChain-LangGraph/), on construit un agent **en no-code** — et on compare ce que chaque approche fait gagner et perdre.

---

## Use case — Briefing matinal

Tous les matins à 8 h 30, un agent prépare un point de départ de journée et le poste sur Slack :

1. **Lit l'agenda du jour** (Google Calendar) et enrichit chaque réunion avec le contexte trouvé dans Gmail et Drive.
2. **Scanne la boîte de réception**, classe chaque mail par urgence, et **rédige un brouillon de réponse** pour les urgents (brouillon — jamais d'envoi automatique).
3. **Extrait les échéances** mentionnées dans les mails récents.
4. **Assemble le briefing**, le **fait relire par un second agent** (*reflection*), et le publie sur Slack.

C'est le même genre d'agent que le TP 4.a, sur un terrain différent : là où le notebook orchestrait des outils Python, ici on orchestre des **services SaaS réels** — avec l'authentification, les quotas et les effets de bord que ça implique.

---

## Les trois documents, dans l'ordre

| # | Document | Quand | Contenu |
|---|---|---|---|
| 1 | [`morning-briefing-prerequis.md`](./morning-briefing-prerequis.md) | **Avant la séance** | Création des comptes externes : clé Groq, Gmail sandbox, projet Google Cloud + OAuth (3 APIs), workspace et webhook Slack. Avec la checklist finale. |
| 2 | [`setup.md`](./setup.md) | Début de séance (~ 30 min) | Lancement de la stack Docker (n8n + Postgres + Qdrant), création du compte owner n8n, et les pièges classiques rencontrés en salle. |
| 3 | [`morning-briefing.md`](./morning-briefing.md) | Cœur du TP (~ 2 h) | Construction du workflow node par node, tests, garde-fous, et comparaison avec l'approche code. |

Le workflow terminé est fourni : [`morning-briefing.json`](./morning-briefing.json), importable dans n8n (*Workflows → Import from File*). Le schéma d'ensemble est dans [`workflow_briefing_quotidien_n8n.svg`](./workflow_briefing_quotidien_n8n.svg).

> Les `.pdf` à côté des `.md` sont les mêmes documents mis en page, pour distribution.

---

## Objectifs

À l'issue de ce TP, vous serez capable de :

1. **Auto-héberger n8n** avec Docker Compose (n8n + Postgres pour la persistance, Qdrant pour la suite RAG).
2. **Configurer une authentification OAuth réelle** — l'étape qui coûte le plus cher en pratique, et que les tutoriels sautent toujours.
3. **Construire un agent multi-outils en no-code** : 25 nodes, dont **5 AI Agents** et **3 Structured Output Parsers**.
4. **Reconnaître les mêmes patterns qu'en code** : *tool use*, *chaining*, *routing* (nodes `IF`), *reflection* (le node `grade_briefing` qui relit le briefing avant publication).
5. **Poser des garde-fous** : brouillons plutôt qu'envois, boîte sandbox, idempotence, déclenchement manuel avant planification.
6. **Arbitrer code vs no-code** sur des critères concrets : vitesse de mise en place, débogage, versionnement, coût, plafond de complexité.

---

## Architecture du workflow

25 nodes, dont :

| Rôle | Nodes |
|---|---|
| Déclencheurs | `Schedule Trigger 8h30` (cron) + `Manual Trigger` (débogage) |
| Sources de données | Google Calendar, Gmail (×4), Google Drive |
| Intelligence | **5 AI Agents** : `classify_urgency` · `draft_replies` · `extract_deadlines` · `assemble_briefing` · `grade_briefing` |
| Sortie structurée | 3 `Structured Output Parser` (urgency, deadlines, grade) |
| Contrôle de flux | 2 boucles `Loop Over Items`, 2 `IF`, 2 `Merge` |
| Publication | `post_to_slack` (HTTP Request sur un webhook entrant) |

Tous les agents partagent **un seul sub-node LLM** (`Groq Chat Model`), ce qui rend le changement de modèle trivial : un seul endroit à modifier.

---

## Pré-requis

- **Docker Desktop** installé et démarré, ~4 Go de RAM libres, ports `5678` / `6333` / `5432` libres.
- **Clé API Groq** (gratuite) — <https://console.groq.com>.
- **Compte Google dédié** (sandbox) + projet Google Cloud avec OAuth configuré pour Gmail, Calendar et Drive.
- **Workspace Slack** avec un webhook entrant.

Tout est détaillé pas à pas dans [`morning-briefing-prerequis.md`](./morning-briefing-prerequis.md). **Comptez ~45 minutes** : à faire avant la séance, pas pendant.

> **Sandbox obligatoire.** Cet agent lit une vraie boîte mail et écrit des brouillons. Utilisez un compte Google créé pour l'occasion, jamais votre compte personnel ou professionnel.

---

## Démarrage rapide

```bash
cd "04 Agents IA/TP-n8n"
docker compose up -d          # n8n + Postgres + Qdrant
open http://localhost:5678    # créer le compte owner à la première visite
```

Puis, dans n8n : *Workflows → Import from File* → `morning-briefing.json`.

> **L'import ne contient aucun credential** — c'est voulu, et c'est le comportement de n8n. Après import, il faut recréer et sélectionner les credentials `Calendar account`, `Gmail account`, `Drive account`, `Groq`, et remplacer l'URL du webhook dans le node `post_to_slack`.

---

## Modèle LLM

Le workflow utilise **`openai/gpt-oss-120b` via Groq**, à travers le node *OpenAI Chat Model* (Groq expose une API compatible OpenAI : il suffit de renseigner `https://api.groq.com/openai/v1` comme Base URL dans le credential).

Deux points à connaître :

- **C'est un modèle à raisonnement.** Il réfléchit avant de répondre ; ce raisonnement est renvoyé dans un champ séparé et n'interfère pas avec les *Structured Output Parsers* — vérifié. Mais il **est facturé** comme de la génération.
- **Ce workflow consomme beaucoup.** `classify_urgency` tourne **une fois par mail**, `draft_replies` une fois par mail urgent, plus 3 agents en aval. Sur une boîte chargée, une seule exécution peut représenter des dizaines d'appels. En salle, limitez le nombre de mails scannés (paramètre du node `scan_inbox`) — sinon le quota journalier du free tier part en une poignée d'exécutions.

Pour changer de modèle : un seul endroit, le sub-node `Groq Chat Model`.

---

## Dépannage

| Symptôme | Cause | Correctif |
|---|---|---|
| n8n ne démarre pas au premier lancement | Postgres n'accepte pas encore les connexions | Déjà traité : le `docker-compose.yml` attend `service_healthy`. Si vous êtes parti d'une version antérieure sans `healthcheck`, un `docker compose up -d` suffit à relancer n8n. |
| `port is already allocated` | 5678, 6333 ou 5432 déjà pris | `lsof -nP -iTCP:5678 -sTCP:LISTEN` puis arrêter le processus, ou changer le port publié |
| `redirect_uri_mismatch` à la connexion Google | l'URL de redirection de n8n n'est pas déclarée dans le client OAuth | Copier l'URL affichée par n8n dans le credential et la coller dans Google Cloud Console (§ 6.4 des pré-requis) |
| Google renvoie « application non vérifiée » | écran de consentement en mode Test | Normal en sandbox : ajouter son compte comme *utilisateur test* (§ 6.3) |
| `Rate limit reached … tokens per day` | quota Groq épuisé — voir la section modèle ci-dessus | Réduire le nombre de mails scannés, ou basculer sur `openai/gpt-oss-20b` (quota distinct) |
| Le workflow tourne mais Slack ne reçoit rien | webhook non remplacé après l'import | Éditer `post_to_slack` : l'URL par défaut est le placeholder `.../REMPLACER/PAR/VOTRE_WEBHOOK` |
| Perte des workflows après un redémarrage | volumes détruits | `docker compose down` **conserve** les volumes ; seul `docker compose down -v` les supprime |

---

## Le reste du module

| TP | Dossier | Ce qu'on construit |
|---|---|---|
| 4.a — LangChain + LangGraph | [`../TP-LangChain-LangGraph/`](../TP-LangChain-LangGraph/) | AI Research Assistant : agent ReAct puis workflow Adaptive RAG, en Python |

> *En code, on écrit la boucle de l'agent. En no-code, on la dessine — et on la débogue sur un canvas au lieu d'une stack trace.*
