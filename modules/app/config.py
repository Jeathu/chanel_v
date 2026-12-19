from pathlib import Path
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dossiers et fichiers de données
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
IMAGES_SUBDIR = "images"
RESULTS_SUBDIR = "results"
FUSION_SUBDIR = "fusion"


CATALOG_FILENAME = "dataset_clean.csv"
VISUAL_EMB_FILENAME = "visual_embeddings.npz"
TEXTUAL_EMB_FILENAME = "textual_embeddings.npz"
RESNET_FINETUNED_FILENAME = "resnet50_finetuned.pt"

FUSION_EMB_FILENAME = "fusion_embeddings.npz"
FUSION_MODELS_FILENAME = "fusion_models.pt"
FUSION_CONFIG_FILENAME = "fusion_config.json"

IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg", ".webp", ".JPG", ".PNG")


# Modèles pré-entraînés et prétraitement
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
SBERT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
WORD_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TEXT_MAX_LENGTH = 64
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TEXT_CORPUS_COLUMNS = ("text_corpus", "title_clean", "title")


# Architectures de fusion
FUSION_LATENT_DIM = 256
MLP_HIDDEN_DIM = 512
MLP_DROPOUT = 0.25
FUSION_EMB_KEYS = ("best_fusion", "late_joint", "gmu", "blackbox_mlp")

DEFAULT_FUSION_CONFIG = {
    "best_method": "Profonde Black-Box (MLP)",
    "best_alpha": 0.75,
    "vis_key": "resnet50_finetuned",
    "txt_key": "sbert",
}


# Recommandation et options UI
DEFAULT_TOP_K = 12
DEFAULT_VISUAL_METHOD = "clip"
DEFAULT_TEXT_METHOD = "clip_text"

VISUAL_METHODS_UI = {
    "ResNet-50 Fine-Tuné": "resnet50_finetuned",
    "CLIP ViT-B/32": "clip",
    "ResNet-50": "resnet50",
}

TEXT_METHODS_UI = {
    "SBERT Multilingue": "sbert",
    "Word Embeddings": "word_embeddings",
    "CLIP Texte": "clip_text",
    "TF-IDF": "tfidf",
}

FUSION_METHODS_UI = {
    "Classique (Late Fusion)": "late",
    "Profonde Black-Box (MLP)": "blackbox_mlp",
    "Profonde Interprétable (GMU)": "gmu",
}
