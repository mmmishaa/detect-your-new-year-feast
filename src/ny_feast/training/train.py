from ny_feast.evaluation.eval import evaluate
from ny_feast.model.utils import save_model
import torch
from tqdm.auto import tqdm
from copy import deepcopy
import math

class ModelEMA:

    def __init__(self, model, decay=0.999, tau=1000):

        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad = False

        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-(self.updates / self.tau)))
        for ema_v, model_v in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if ema_v.is_floating_point():
                ema_v.mul_(d).add_(model_v.detach(), alpha=1-d)
            else:
                ema_v.copy_(model_v)

def train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, ema=None, grad_accum_steps=1):
    model.train()
    epoch_loss = 0
    skipped_batches = 0
    device_type = torch.device(device).type
    use_amp = (device_type == "cuda" and scaler is not None)
    if scaler is None:
        scaler = torch.amp.GradScaler(device_type, enabled=False)

    optimizer.zero_grad(set_to_none=True)
    has_grads = False
    for step, (images, targets) in enumerate(tqdm(train_loader, desc="Training", leave=False)):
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

        scaler.scale(loss / grad_accum_steps).backward()
        has_grads = True

        if ((step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader)) and has_grads:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            scaler.step(optimizer)
            scaler.update()
            has_grads = False
            optimizer.zero_grad(set_to_none=True)

            if ema is not None: 
                ema.update(model)

        epoch_loss += loss.item()

    return epoch_loss / max(1, len(train_loader) - skipped_batches), skipped_batches
            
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
    test_config,
    ema=None,
    grad_accum_steps=1
):
    history = []
    best_val_map = -1
    skipped_batches_all = 0
    eval_model = ema.ema if ema is not None else model
    for epoch in tqdm(range(epochs), desc="Epoch"):
        train_loss, skipped_batches = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, ema, grad_accum_steps)
        per_class_val_ap, val_map = evaluate(eval_model, device=device, **test_config)
        skipped_batches_all += skipped_batches
        print(f"Epoch: {epoch + 1} Train Loss: {train_loss:.4f} Val mAP: {val_map:.4f} Skipped Batches: {skipped_batches_all}")
        if skipped_batches > 100:
            break
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_map": val_map, "per_class_val_ap": per_class_val_ap})

        if val_map > best_val_map:
            best_val_map = val_map
            save_model(model, **save_config)
            if ema is not None:
                save_model(ema.ema, model_name=f"{save_config['model_name']}_ema", path=save_config["path"])

        scheduler.step()

    return history

        
