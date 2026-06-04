# Métriques d'évaluation RAG : Guide détaillé

Les systèmes RAG (Retrieval-Augmented Generation) combinent deux étapes critiques : la **récupération** (retrieval) de documents pertinents et la **génération** d'une réponse. Pour évaluer un tel système, on ne peut pas se contenter de juger la réponse finale : il faut isoler chaque étape pour identifier d'où viennent les erreurs.

Ce document détaille les quatre métriques principales du framework **RAGAS**, leur intuition, leur formule, et un exemple complet de calcul pour chacune.

---

## 1. Contexte : pourquoi ces quatre métriques ?

Un système RAG fonctionne en deux temps :

1. **Retrieval** : à partir d'une question, on récupère des *chunks* (extraits de documents) depuis une base de connaissances.
2. **Generation** : un LLM utilise ces chunks comme contexte pour générer une réponse.

Chaque étape peut échouer indépendamment :

- Le retrieval peut ramener des chunks hors-sujet → **Context Precision** faible.
- Le retrieval peut oublier des informations cruciales → **Context Recall** faible.
- Le LLM peut halluciner malgré un bon contexte → **Faithfulness** faible.
- Le LLM peut répondre à côté de la question → **Answer Relevancy** faible.

On a donc besoin de quatre métriques distinctes, deux par étape.

---

## 2. Les métriques de *retrieval*

### 2.1 Context Precision

**Question posée :** *Parmi les chunks que j'ai récupérés, combien sont réellement pertinents ?*

**Intuition :** Si on récupère 10 chunks mais que seulement 2 sont utiles, on pollue le contexte avec du bruit. Le LLM risque de se laisser distraire, et on consomme inutilement des tokens.

**Formule de base :**

$$\text{Context Precision} = \frac{\text{nombre de chunks pertinents}}{\text{nombre de chunks récupérés}}$$

En pratique, RAGAS utilise une version pondérée par le rang : un chunk pertinent placé en première position compte plus qu'un chunk pertinent placé en dernière position (car les LLM accordent plus d'attention au début du contexte). La formule devient :

$$\text{Context Precision@K} = \frac{\sum_{k=1}^{K} \big(\text{Precision@k} \times v_k\big)}{\text{nombre total de chunks pertinents dans le top K}}$$

où $v_k \in \{0, 1\}$ indique si le chunk au rang $k$ est pertinent, et $\text{Precision@k}$ est la précision calculée sur les $k$ premiers chunks.

#### Exemple

**Question :** *Quelle est la capitale de la France et quelle est sa population ?*

**Chunks récupérés (top 4) :**

| Rang | Chunk | Pertinent ? |
|---|---|---|
| 1 | "Paris est la capitale de la France." | ✅ |
| 2 | "La tour Eiffel mesure 330 mètres." | ❌ |
| 3 | "Paris compte environ 2,1 millions d'habitants." | ✅ |
| 4 | "Le métro parisien a été inauguré en 1900." | ❌ |

**Calcul simple :**

$$\text{Precision} = \frac{2}{4} = 0{,}50$$

**Calcul pondéré (RAGAS) :**

- Precision@1 = 1/1 = 1,00 ; $v_1$ = 1 → contribution : 1,00
- Precision@2 = 1/2 = 0,50 ; $v_2$ = 0 → contribution : 0
- Precision@3 = 2/3 ≈ 0,67 ; $v_3$ = 1 → contribution : 0,67
- Precision@4 = 2/4 = 0,50 ; $v_4$ = 0 → contribution : 0

$$\text{Context Precision@4} = \frac{1{,}00 + 0{,}67}{2} \approx 0{,}83$$

Le score pondéré (0,83) est meilleur que le score simple (0,50) parce que les chunks pertinents sont relativement bien classés. Si on avait inversé l'ordre (les pertinents en position 3 et 4), le score pondéré aurait été plus bas.

---

### 2.2 Context Recall

**Question posée :** *A-t-on récupéré toutes les informations nécessaires pour répondre ?*

**Intuition :** On peut avoir une précision parfaite (tous les chunks récupérés sont pertinents) mais avoir oublié des informations critiques. Le recall mesure la complétude de la récupération.

**Formule :**

$$\text{Context Recall} = \frac{\text{nombre d'affirmations de la réponse de référence présentes dans le contexte}}{\text{nombre total d'affirmations dans la réponse de référence}}$$

Cette métrique nécessite une **réponse de référence** (ground truth). On décompose cette réponse en affirmations atomiques, puis on vérifie pour chacune si elle peut être déduite du contexte récupéré.

#### Exemple

**Question :** *Qui a écrit "Les Misérables" et en quelle année ?*

**Réponse de référence :** *"Les Misérables a été écrit par Victor Hugo et publié en 1862. Le roman se déroule principalement à Paris pendant la première moitié du XIXe siècle."*

**Décomposition en affirmations atomiques :**

1. Les Misérables a été écrit par Victor Hugo.
2. Le roman a été publié en 1862.
3. Le roman se déroule principalement à Paris.
4. L'action se déroule pendant la première moitié du XIXe siècle.

**Chunks récupérés :**

- Chunk A : "Victor Hugo, écrivain français du XIXe siècle, est l'auteur des Misérables."
- Chunk B : "Les Misérables, publié en 1862, est considéré comme un chef-d'œuvre."

**Vérification :**

| Affirmation | Présente dans le contexte ? |
|---|---|
| Écrit par Victor Hugo | ✅ (Chunk A) |
| Publié en 1862 | ✅ (Chunk B) |
| Se déroule à Paris | ❌ |
| Première moitié du XIXe siècle | ❌ |

$$\text{Context Recall} = \frac{2}{4} = 0{,}50$$

**Interprétation :** Le contexte couvre l'auteur et la date, mais pas le cadre géographique ni temporel. Pour améliorer ce score, il faudrait ajouter des chunks décrivant le contenu du roman.

---

## 3. Les métriques de *génération*

### 3.1 Faithfulness (Fidélité)

**Question posée :** *La réponse générée est-elle ancrée dans le contexte, ou le LLM a-t-il inventé des choses ?*

**Intuition :** Un système RAG doit s'appuyer sur ses sources. Si le LLM ajoute des informations qui ne sont pas dans le contexte, même si elles sont vraies, c'est problématique : on perd la traçabilité et on s'expose à des hallucinations.

**Formule :**

$$\text{Faithfulness} = \frac{\text{nombre d'affirmations de la réponse soutenues par le contexte}}{\text{nombre total d'affirmations dans la réponse}}$$

#### Procédure de calcul

1. Extraire toutes les affirmations atomiques de la réponse générée.
2. Pour chaque affirmation, vérifier si elle peut être inférée du contexte récupéré.
3. Calculer le ratio.

#### Exemple

**Question :** *Parle-moi d'Albert Einstein.*

**Contexte récupéré :** *"Albert Einstein (1879-1955) était un physicien théoricien d'origine allemande. Il a développé la théorie de la relativité et a reçu le prix Nobel de physique en 1921 pour ses travaux sur l'effet photoélectrique."*

**Réponse générée :** *"Albert Einstein était un physicien allemand né en 1879. Il a développé la théorie de la relativité et a reçu le prix Nobel en 1921. Il jouait également du violon et a émigré aux États-Unis en 1933."*

**Décomposition en affirmations :**

| # | Affirmation | Soutenue par le contexte ? |
|---|---|---|
| 1 | Einstein était un physicien allemand | ✅ |
| 2 | Né en 1879 | ✅ |
| 3 | A développé la théorie de la relativité | ✅ |
| 4 | A reçu le prix Nobel en 1921 | ✅ |
| 5 | Jouait du violon | ❌ (vrai mais absent du contexte) |
| 6 | A émigré aux États-Unis en 1933 | ❌ (vrai mais absent du contexte) |

$$\text{Faithfulness} = \frac{4}{6} \approx 0{,}67$$

**Point important :** Les affirmations 5 et 6 sont historiquement vraies, mais elles comptent comme des "hallucinations" au sens RAG, car le système les a produites sans support dans le contexte. C'est un problème de traçabilité : si demain le LLM dit qu'Einstein jouait du saxophone (faux), on ne pourra pas le détecter.

---

### 3.2 Answer Relevancy (Pertinence de la réponse)

**Question posée :** *La réponse répond-elle bien à la question posée, ou part-elle dans des digressions ?*

**Intuition :** Une réponse peut être factuellement correcte et ancrée dans le contexte tout en étant à côté de la plaque. Si on demande "Quelle est la capitale de la France ?" et que la réponse est "La France est un pays européen avec une riche histoire culinaire", c'est juste mais hors-sujet.

**Formule :** L'idée astucieuse de RAGAS est de procéder par *reverse engineering*. On demande à un LLM de générer plusieurs questions qui auraient pu donner cette réponse, puis on mesure la similarité cosinus entre ces questions générées et la question originale.

$$\text{Answer Relevancy} = \frac{1}{N} \sum_{i=1}^{N} \cos(E_{q_i}, E_{q_{\text{original}}})$$

où :
- $N$ est le nombre de questions générées (typiquement 3 à 5),
- $E_{q_i}$ est l'embedding de la question générée $i$,
- $E_{q_{\text{original}}}$ est l'embedding de la question originale,
- $\cos$ est la similarité cosinus.

#### Pourquoi ce détour ?

Si la réponse répond bien à la question, alors les questions qu'on peut "reconstruire" depuis cette réponse seront proches de la question originale. À l'inverse, si la réponse digresse, les questions reverse-générées s'éloigneront.

#### Exemple

**Question originale :** *Quels sont les bienfaits de la méditation ?*

**Réponse générée :** *"La méditation réduit le stress, améliore la concentration et favorise un meilleur sommeil. Elle peut aussi diminuer l'anxiété."*

**Questions reverse-générées par le LLM (à partir de la réponse seule) :**

1. "Quels sont les effets positifs de la méditation ?"
2. "En quoi la méditation est-elle bénéfique ?"
3. "Quels avantages apporte la pratique de la méditation ?"

**Calcul des similarités cosinus** (valeurs illustratives) :

| Question reverse | Similarité avec l'originale |
|---|---|
| Q1 | 0,94 |
| Q2 | 0,89 |
| Q3 | 0,92 |

$$\text{Answer Relevancy} = \frac{0{,}94 + 0{,}89 + 0{,}92}{3} \approx 0{,}92$$

**Score élevé** : la réponse est très pertinente par rapport à la question.

#### Contre-exemple

**Question originale :** *Quels sont les bienfaits de la méditation ?*

**Réponse générée :** *"La méditation est une pratique ancienne originaire d'Inde, popularisée en Occident dans les années 1960."*

**Questions reverse-générées :**

1. "Quelle est l'origine de la méditation ?"
2. "Quand la méditation est-elle apparue en Occident ?"
3. "D'où vient la méditation ?"

**Similarités** : autour de 0,40 à 0,55. La réponse est factuelle, mais ne répond pas à la question des *bienfaits*.

$$\text{Answer Relevancy} \approx 0{,}48$$

---

## 4. Tableau récapitulatif

| Métrique | Étape | Mesure | Nécessite ground truth ? |
|---|---|---|---|
| **Context Precision** | Retrieval | Pureté des chunks récupérés | Oui (pour juger la pertinence) |
| **Context Recall** | Retrieval | Complétude des chunks récupérés | Oui (réponse de référence) |
| **Faithfulness** | Génération | Ancrage de la réponse dans le contexte | Non |
| **Answer Relevancy** | Génération | Adéquation réponse ↔ question | Non |

---

## 5. Comment interpréter les scores ensemble

Les quatre métriques sont **complémentaires** et révèlent des problèmes différents :

- **Faithfulness élevée + Answer Relevancy faible** → le LLM répète fidèlement le contexte, mais à côté de la question. Le retrieval ramène du contenu hors-sujet.
- **Faithfulness faible + Answer Relevancy élevée** → le LLM répond bien à la question mais hallucine. Le contexte ne contient pas l'info, le modèle compense avec sa mémoire interne.
- **Context Precision élevée + Context Recall faible** → on récupère du contenu de qualité, mais incomplet. Il faut augmenter $k$ ou diversifier la recherche.
- **Context Precision faible + Context Recall élevée** → on récupère tout ce qu'il faut, mais avec beaucoup de bruit. Il faut un meilleur reranker ou un filtre de pertinence.

Un système RAG bien équilibré doit viser les quatre métriques au-dessus de 0,80 environ, avec une attention particulière à la **Faithfulness** qui est souvent considérée comme la plus critique (les hallucinations sont les erreurs les plus coûteuses en production).

---

## 6. Implémentation pratique

En pratique, on n'évalue pas ces métriques à la main. Le framework **RAGAS** (Python, open source) automatise le calcul. Le pipeline ressemble à :

```python
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)

dataset = {
    "question": [...],
    "answer": [...],         # réponses générées par le RAG
    "contexts": [...],       # chunks récupérés par le retriever
    "ground_truth": [...],   # réponses de référence
}

results = evaluate(
    dataset,
    metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
)
```

L'extraction d'affirmations atomiques, la vérification d'inférence et la génération de questions reverse sont déléguées à un LLM juge (souvent GPT-4 ou Claude). C'est pour cela qu'on parle de **LLM-as-a-judge** : on utilise un modèle pour évaluer un autre modèle.

