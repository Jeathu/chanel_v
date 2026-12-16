
# Projet de recommandation multimodale CHANEL

## Objectif

Ce projet compare plusieurs représentations des produits du jeu de données
`DBQ/Chanel.Product.prices.Germany`, puis propose une recherche par image,
par texte ou par image + texte.

## Structure minimale

```text
app.py                        Application Streamlit
main.py                       Lance tout le pipeline
build_embeddings.py           Génère les embeddings et l'évaluation
config.py                     Chemins et paramètres centraux
modules/preprocessing/data.py Nettoyage, titres, doublons et rapports
modules/preprocessing/images.py Téléchargement et inspection des images
modules/textual/descriptors.py TF-IDF, FastText, Transformer
modules/visual/descriptors.py HOG, couleur, ResNet, CLIP
modules/recommendation/similarity.py Cosinus et recherche combinée
notebook/01_EDA.ipynb         EDA interactive existante
```

### Simplification effectuée

- `main.py` est l’unique point d’entrée pour la préparation du catalogue.
- `modules/preprocessing/text.py` reste séparé : il contient uniquement le
  nettoyage des titres et le marquage des valeurs manquantes, hors de `data.py`.
- Les dossiers `data/results/` et `results/` peuvent contenir les sorties
  générées; les embeddings sont centralisés dans `data/results/` pour que
  l’application les charge depuis un seul emplacement.
- Les dossiers `modules/visual`, `modules/textual` et
  `modules/recommendation` sont conservés parce qu’ils séparent clairement
  les trois familles de calculs sans ajouter une couche d’abstraction.

## Installation

Depuis PowerShell :

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Télécharger et encoder tous les produits

La pipeline télécharge toutes les URLs uniques du catalogue complet, soit
jusqu'à 1428 lignes après nettoyage et déduplication.

```powershell
python main.py
```

La première exécution peut être lente : les images et les modèles
pré-entraînés doivent être téléchargés depuis leurs sources respectives.

## Générer le projet complet

```powershell
python main.py
```

Puis lancer l'application :

```powershell
streamlit run app.py
```

## Descripteurs

### Visuels

- **Couleur HSV** : méthode classique simple
- **HOG** : méthode classique fondée sur les contours
- **ResNet-18** : extraction directe depuis un réseau pré-entraîné
- **EfficientNet-B0** : extraction directe avec un autre réseau pré-entraîné

### Textuels

- **TF-IDF** : représentation sparse classique
- **Word2Vec** : embedding entraîné sur les titres du catalogue
- **FastText** : embedding statique entraîné sur le même corpus avec
  sous-mots

## Décisions sur les données

- Les titres `n.a.`, `N.A.`, `null` ou vides sont conservés dans le catalogue
  avec un indicateur `title_missing`.
- Les titres manquants sont retirés des expériences textuelles afin de ne pas
  inventer une description.
- Une ligne sans image est conservée dans le catalogue mais exclue des
  embeddings visuels.
- Les doublons sont supprimés selon `product_code`.
- Les prix premium sont conservés, car ils représentent vraisemblablement des
  produits réels et non des erreurs.
- Les valeurs du catalogue ne sont pas artificiellement remplies par des
  moyennes ou des modèles génératifs.

## Évaluation

Pour les méthodes visuelles et textuelles, l'évaluation compare :

- La similarité moyenne entre produits de la même catégorie
- La similarité moyenne entre catégories différentes
- Les distances entre quelques produits représentatifs
- Une projection des embeddings en deux dimensions

Une méthode est préférable lorsqu'elle augmente la similarité intra-classe
sans augmenter excessivement la similarité inter-classe.

## Résultats EDA observés

Les constats suivants proviennent du notebook `notebook/01_EDA.ipynb` complété
avec les 1428 lignes actuellement présentes dans `data/dataset.csv` :

- 51 catégories secondaires ; les plus représentées sont `READY-TO-WEAR`
  (243), `COSTUME JEWELRY` (127), `SUNGLASSES` (99), `WOMEN` (88),
  `WATCHES` (87) et `HANDBAGS` (61).
- 46 titres sont manquants après normalisation des valeurs `n.a.`, `N/A`,
  `null`, `none` et chaînes vides. Ils sont conservés avec
  `title_missing=True`, puis exclus des expériences textuelles.
- 524 lignes n'ont pas d'image téléchargeable. Elles restent dans le catalogue,
  mais sont exclues des embeddings visuels.
- Le prix médian vaut 1415 EUR ; la moyenne vaut 6076 EUR et le maximum
  142000 EUR. Cette asymétrie justifie l'EDA, pas une suppression automatique
  des valeurs extrêmes : elles peuvent représenter des bijoux réels.
- La longueur moyenne des titres vaut environ 39 caractères, la médiane 36.
- 604 titres sont dupliqués exactement selon la colonne calculée. Les
  doublons visuels sont évalués avec pHash, sans supprimer les variantes
  produit distinctes sans preuve supplémentaire.

## Prétraitement et décisions

- **Titres** : marqueurs manquants conservés; nettoyage du texte en minuscules,
  suppression minimale de la ponctuation et conservation des mots;
  pas de lemmatisation imposée au modèle transformer.
- **Images** : conversion RGB, taille 224x224, fond blanc; exclusion des fichiers
  invalides. HOG utilise 128x128 en niveaux de gris.
- **Catégories** : aucune augmentation agressive ni sous-échantillonnage dans
  le pipeline principal. Une pondération équilibrée est utilisée lors du
  modèle visuel et comparée au modèle non pondéré.
- **Doublons** : déduplication par `product_code`; détection exacte des titres;
  pHash pour une vérification visuelle. Une identité par prix + titre seule
  n'est pas considérée comme preuve suffisante.
- **LLM image** : aucune génération d'image n'est intégrée. Elle n'est pas
  prescrite par le sujet et serait artificielle pour un catalogue de produits
  réels. Elle pourrait être testée uniquement comme augmentation contrôlée
  après comparaison du baseline.

## Descripteurs

Le pipeline contient:

- visuels classiques: couleur HSV et HOG;
- direct deep learning: ResNet-18, EfficientNet-B0, ViT-B/16 et CLIP;
- adaptatif: classement linéaire équilibré/non équilibré sur les features ViT;
- textes: TF-IDF ngrammes (1,2), Word2Vec, FastText et modèle transformer
  multilingue; encodage CLIP texte-image.

Toutes les comparaisons utilisent le cosinus. t-SNE visualise les embeddings
sur les catégories les plus représentées. Les catégories rares ne sont pas
sur-représentées artificiellement.

## Recherche combinée

Le poids par défaut est 0.5/0.5: les modalités visuelle et textuelle sont
comparables dans le sujet et aucune validation expérimentale ne justifie encore
un biais. Chaque vecteur est normalisé avant le produit scalaire.
Le curseur permet de tester 0.0 à 1.0 sans modifier les vecteurs/catalogue.

## Séries temporelles

Le jeu de données contient un prix statique par produit, sans date ni historique.
Il n'y a donc pas de série temporelle, de fenêtrage ou de prévision à appliquer:
ces concepts du cours seraient inexacts pour `price_eur`.