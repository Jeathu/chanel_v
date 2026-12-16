# Justification des choix méthodologiques

## 1. Méthodes de cours mobilisées

Ce projet mobilise le cours d'indexation d'images pour le redimensionnement,
la normalisation, les histogrammes couleur, HOG, les CNN pré-entraînés et
l'indexation multimodale. Il mobilise le cours d'indexation de texte pour la
tokenisation, la normalisation morpho-lexicale, TF-IDF, les embeddings de mots,
FastText et les modèles contextuels. Le cours sur les séries temporelles n'est
pas utilisé car `price_eur` est une mesure transversale sans horodatage.

## 2. EDA et nettoyage

### Colonnes conservées
`product_code`, `title`, `category1_code`, `category2_code`, `price_eur`,
`imageurl` et `itemurl` sont conservés. Cette sélection réduit les variables
sans informer la recommandation. Elle reprend les variables retenues dans le
notebook d'EDA.

**Titres manquants** : marquage et chaîne vide. Alternative de suppression
rejetée car elle ferait perdre image/catégorie/prix. Alternative d'imputation
sémantique rejetée car elle inventerait une description.

**Prix** : conversion numérique en EUR, conservation des valeurs extrêmes.
Le log est uniquement employé pour la visualisation. Suppression des outliers
rejetée car les montants élevés peuvent être des montants de bijoux réels.

**Images manquantes** : exclusion des embeddings visuels uniquement.
Conservation dans le catalogue pour recherche textuelle. Imputation par une
image générique rejetée car elle créerait des faux voisins visuels.

**Catégories** : pondération pour l'adaptation ViT; pas d'oversampling ou
d'augmentation agressive. Alternative rejetée ici à cause de la taille limitée
et du risque de dupliquer des photos très proches.

**Doublons** : produit par `product_code`; titre nettoyé exact; pHash pour
contrôle visuel. L'identité titre+prix n'est pas une règle suffisante.

## 3. Descripteurs visuels

- **HSV** : descripteur couleur simple issu du cours image. Acceptable pour
  comparer les couleurs globales, mais insuffisant pour la forme.
- **HOG** : captures les contours/structures, utile pour sacs, montures et
  emballages. Alternative LBP écartée comme objectif principal car le catalogue
  privilégie les formes et contours.
- **ResNet-18** : extraction directe pré-entraînée. Paramètre: 224x224,
  couches de classification retirées.
- **EfficientNet-B0** : second réseau compact pour une comparaison.
- **ViT-B/16** : représentation globale basée sur les relations spatiales.
- **Adaptation linéaire ViT** : compare extraction directe et décision adaptée,
  avec/sans pondération. Le catalogue est petit et déséquilibré, donc
  l'entraînement complet est remplacé par une tête linéaire reproductible.
- **CLIP** : encodeur visuel-textuel pré-entraîné pour la similarité
  intermodale. Alternative centre de génération d'image rejetée.

Évaluation: cosinus, cohérence intra-classe, séparation inter-classe, t-SNE,
accuracy et balanced accuracy pour la tête adaptée.

## 4. Descripteurs textuels

- **Nettoyage** : minuscules et séparation; optionnel pour les transformers
  où la tokenisation native est conservée.
- **TF-IDF** : baseline sparse avec unigrammes/bigrammes et maximum 5000
  features. Choix explicite pour la lisibilité et l'efficacité.
- **Word2Vec** : fenêtre 5, vecteur 100, entraîné sur le catalogue. Faible
  contexte retenu pour comparer une méthode dense locale.
- **FastText** : sous-mots utiles aux variantes allemandes/morphologiques.
  Représentation 100 dimensions et fenêtre 5.
- **Transformer multilingue** : meilleur traitement des descriptions courtes
  et des relations syntaxiques/sémantiques que les moyennes statiques.
- **CLIP texte** : partage l'espace avec CLIP image pour la recherche combinée.

Le stemming/lemmatisation n'est pas imposé aux modèles contextuels; il reste
une alternative optionnelle pour TF-IDF si les tests montrent une amélioration.

## 5. Similarité et combinaison

Le cosinus est retenu car les modèles produisent des vecteurs de tailles
différentes et le cosinus normalise leur norme. Poids par défaut 0.5/0.5.
Ce choix est neutre: sans jeu de vérité terrain dans le sujet, il ne faut pas
prétendre qu'un poids asymétrique est optimal. Les poids peuvent être modifiés
dans l'application sans réentraîner les vecteurs.

## 6. Séries temporelles

Un prix isolé par produit n'est pas une série temporelle. Sans timestamps,
pas de stationnarité, autocorrélation, fenêtre glissante ou prévision.
Le prix reste uniquement une variable EDA.

## 7. Génération d'images par LLM

Non retenue. Elle n'apparaît pas dans le sujet/cours et ne représente pas
des produits réellement disponibles. Elle pourrait augmenter artificiellement
les classes rares, avec un risque de biais/domain gap. Seules les augmentations
géométriques légères et reproductibles pourraient être testées après le baseline.

## 8. Structure simplifiée

`main.py` est supprimé parce qu'il répète les opérations déjà centrales dans
`main.py`. `modules/preprocessing/text.py` reste séparé de `data.py`,
car le nettoyage des titres relève de son propre traitement textuel et ne doit
pas être mélangé au chargement et aux rapports du catalogue.
