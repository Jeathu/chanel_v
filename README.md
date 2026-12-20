# ChanelMatch - Système de recommandation multimodale

Projet réalisé dans le cadre du **M2 BD à Paris 8** par **Jeathusan** et **Emmanuel**.  
L'application permet de rechercher et recommander des produits Chanel par **image**, par **texte** ou en mode **combiné (image + texte)** à l'aide de la similarité cosinus et de modèles de fusion multimodale.

- **Site web à tester :** https://chanelmatch.streamlit.app/
- **Dépôt GitHub :** https://github.com/Jeathu/chanel_v

- **Rapport du projet :** https://e.pcloud.link/publink/show?code=XZs6X57ZGxhXvdvrh8Vptu5r6hT7Dz1lz2mX5wUbJ2v2abeVY340


<br>

## Fonctionnalités

- **Recherche par image :** `CLIP ViT-B/32`, `ResNet-50`, `ResNet-50 Fine-Tuné`
- **Recherche par texte :** `CLIP Texte`, `SBERT Multilingue`, `Word Embeddings (MiniLM)`, `TF-IDF`
- **Recherche combinée :** `Fusion profonde (MLP)`, `GMU` et `Fusion tardive (Late Fusion)`

## Installation et exécution

### 1. Cloner le projet
```bash
git clone https://github.com/Jeathu/chanel_v.git
cd chanel_v
```

### 2. Créer et activer l'environnement virtuel
https://docs.astral.sh/uv/
```bash
uv venv
```

- **Windows (PowerShell) :**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Linux / macOS :**
  ```bash
  source .venv/bin/activate
  ```

### 3. Installer les dépendances
```bash
uv pip install -r requirements.txt
```

### 4. Lancer l'application
```bash
streamlit run app.py
```
