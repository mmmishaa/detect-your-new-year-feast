from ny_feast.evaluation.eval import evaluate
from ny_feast.model.utils import save_model
import torch
from tqdm.auto import tqdm

def train_one_epoch(model, train_loader, optimizer, criterion, scaler, device):
    model.train()
    epoch_loss = 0
    skipped_batches = 0
    device_type = torch.device(device).type
    use_amp = (device_type == "cuda" and scaler is not None)
    if scaler is None:
        scaler = torch.amp.GradScaler(device_type, enabled=False)

    for images, targets in tqdm(train_loader, desc="Training", leave=False):
        optimizer.zero_grad(set_to_none=True)
        images = [img.to(device) for img in images]
        targets = [{"boxes": target["boxes"].to(device), "labels": target["labels"].to(device)} for target in targets]
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=use_amp):
            if criterion is None:
                loss_dict = model(images, targets)
            else:
                loss_dict = criterion(model(images), targets)

            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                skipped_batches += 1
                continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)

        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    return epoch_loss / (len(train_loader) - skipped_batches), skipped_batches
            
def train(
    model, 
    epochs, 
    train_loader,
    optimizer, 
    criterion, 
    scaler, 
    scheduler, 
    device,
    save_config,
    test_config
):
    history = []
    best_val_map = -1
    skipped_batches_all = 0
    for epoch in tqdm(range(epochs), desc="Epoch"):
        train_loss, skipped_batches = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        per_class_val_ap, val_map = evaluate(model, device=device, **test_config)
        skipped_batches_all += skipped_batches
        print(f"Epoch: {epoch + 1} Train Loss: {train_loss:.4f} Val mAP: {val_map:.4f} Skipped Batches: {skipped_batches_all}")
        if skipped_batches > 100:
            break
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_map": val_map, "per_class_val_ap": per_class_val_ap})

        if val_map > best_val_map:
            best_val_map = val_map
            save_model(model, **save_config)

        scheduler.step()

    return history

        
