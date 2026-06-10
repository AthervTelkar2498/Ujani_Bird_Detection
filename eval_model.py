import sys
import logging
from pathlib import Path
from collections import Counter
import torch
import yaml

sys.path.insert(0, ".")
from backend.config import SPLITS_DIR, DATASET_YAML, MODELS_DIR, BEHAVIOUR_CLASSES, NUM_BEHAVIOURS
from backend.ai.train_classifier import PakshiBirdNet, PakshiDataset, VAL_TRANSFORM
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def evaluate():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with open(DATASET_YAML, "r") as f:
        ds_config = yaml.safe_load(f)
    species_names = list(ds_config["names"].values())
    
    val_ds = PakshiDataset(SPLITS_DIR / "val", species_names, transform=VAL_TRANSFORM)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    model = PakshiBirdNet(num_species=ds_config["nc"], num_behaviour=NUM_BEHAVIOURS).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "pakshi_birdnet.pt", map_location=device))
    model.eval()
    
    bh_correct = Counter()
    bh_total_per_class = Counter()
    
    with torch.no_grad():
        for imgs, sp_labels, bh_labels in val_loader:
            imgs = imgs.to(device)
            bh_labels = bh_labels.to(device)
            _, bh_logits = model(imgs)
            _, bh_pred = bh_logits.max(dim=1)
            
            for i in range(imgs.size(0)):
                true_bh = bh_labels[i].item()
                pred_bh = bh_pred[i].item()
                bh_total_per_class[true_bh] += 1
                if pred_bh == true_bh:
                    bh_correct[true_bh] += 1

    logger.info("=" * 60)
    logger.info("FINAL EVALUATION — Per-Class Behaviour Accuracy")
    logger.info("=" * 60)
    logger.info("%-24s %7s %7s %8s", "CLASS", "CORRECT", "TOTAL", "ACC(%)")
    logger.info("-" * 48)
    
    overall_correct = 0
    overall_total = 0
    for idx, bh_name in enumerate(BEHAVIOUR_CLASSES):
        correct = bh_correct.get(idx, 0)
        total = bh_total_per_class.get(idx, 0)
        acc = 100 * correct / max(total, 1)
        overall_correct += correct
        overall_total += total
        logger.info("%-24s %7d %7d %7.1f%%", bh_name, correct, total, acc)
        
    overall_acc = 100 * overall_correct / max(overall_total, 1)
    logger.info("-" * 48)
    logger.info("%-24s %7d %7d %7.1f%%", "OVERALL", overall_correct, overall_total, overall_acc)

if __name__ == "__main__":
    evaluate()
