
**Factuelle isolée** — Pour une question simple cherchant un fait précis dans un document (ex: « En quelle année BERT a été publié ? »), Vector RAG suffit car la similarité sémantique trouve directement le passage ; le graphe n'apporte rien de plus.

**Résumé d'un document** — Résumer un document unique fonctionne bien avec Vector RAG (récupération de chunks pertinents) ; le graphe est sous-exploité car il n'y a pas de relations complexes à parcourir.

**Multi-hop / relationnelle** — Pour les questions nécessitant de chaîner plusieurs faits (« Quels modèles dérivés de BERT utilisent MLM et ont été publiés après 2019 ? »), seul Graph RAG excelle car il peut traverser les relations entité→entité, là où Vector RAG échoue à connecter des chunks distants.

**Requête globale sur corpus** — Pour des questions transversales (« Quelles sont les grandes tendances dans ce corpus de 10 000 papiers ? »), le graphe permet une vue agrégée via communautés/clusters, alors que Vector RAG ne récupère que des passages locaux sans vision d'ensemble.

**Paraphrases / synonymes** — Vector RAG gère nativement la variation linguistique (« voiture » ≈ « automobile ») grâce aux embeddings sémantiques ; le graphe dépend du nommage exact des entités et peine si la résolution d'entités est imparfaite.

**Corpus très large** — Vector RAG passe bien à l'échelle (millions de chunks indexés efficacement), tandis que la construction et maintenance d'un graphe sur un très gros corpus devient coûteuse et complexe.

**Coût d'ingestion** — Vector RAG = simple embedding + indexation ; Graph RAG nécessite extraction d'entités, de relations et résolution par LLM, donc beaucoup plus d'appels coûteux.

**Maintenance** — Un index vectoriel se met à jour facilement (ajout de chunks) ; un graphe demande une maintenance continue (fusion d'entités, cohérence du schéma, mise à jour des relations).

**Explicabilité** — Graph RAG est traçable car on peut montrer le chemin exact dans le graphe qui a mené à la réponse (entités et relations utilisées), alors que Vector RAG ne fournit que des chunks sources sans logique explicite.

**Temps de mise en œuvre** — Vector RAG se déploie en quelques jours (embedding + base vectorielle), Graph RAG demande des semaines (conception d'ontologie, extraction, validation, tuning du pipeline).

**Conclusion implicite du tableau** : l'approche **Hybride** combine le meilleur des deux mondes (sémantique + relationnel) au prix d'une complexité accrue — c'est le bon choix dès que les requêtes mélangent faits simples et raisonnement multi-hop.